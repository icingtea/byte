#include <torch/torch.h>
#include <iostream>

struct Config {
    int64_t context_window;
    int64_t vocab_size;
    int64_t model_dimension;
    int64_t batch_size;
    int64_t num_heads;
    int64_t num_layers;
};

struct CharEmbeddingsImpl : torch::nn::Module {
    Config cfg;

    torch::nn::Embedding embedding{nullptr};

    CharEmbeddingsImpl(Config cfg) : cfg(cfg) {
        embedding = register_module("embedding", torch::nn::Embedding(torch::nn::EmbeddingOptions(cfg.vocab_size, cfg.model_dimension).padding_idx(0)));
    }

    torch::Tensor forward(torch::Tensor one_hots) {
        return embedding(one_hots);
    }
};
TORCH_MODULE(CharEmbeddings);

struct MultiHeadSelfAttentionImpl : torch::nn::Module {
    Config cfg;

    torch::nn::Linear qkv{nullptr};
    torch::nn::Linear projection{nullptr};

    MultiHeadSelfAttentionImpl(Config cfg) : cfg(cfg) {
        qkv = register_module("qkv", torch::nn::Linear(torch::nn::LinearOptions(cfg.model_dimension, 3 * cfg.model_dimension)));
        projection = register_module("projection", torch::nn::Linear(torch::nn::LinearOptions(cfg.model_dimension, cfg.model_dimension)));
    }

    torch::Tensor forward(torch::Tensor input_embeddings) {
        int64_t batch_size = input_embeddings.size(0);
        int64_t sequence_length = input_embeddings.size(1);
        int64_t embedding_dim = input_embeddings.size(2);

        int64_t head_dim = embedding_dim / cfg.num_heads;

        auto QKV = qkv(input_embeddings).chunk(3, -1);
        // QKV[i]: (batch_size, sequence_length, embedding_dim)

        auto Q = QKV[0], K = QKV[1], V = QKV[2];
        
        auto heads = [&](torch::Tensor X){
            return X.view({batch_size, sequence_length, cfg.num_heads, head_dim}).transpose(1, 2);
            // (batch_size, num_heads, sequence_length, head_dim)
        };

        Q = heads(Q), K = heads(K), V = heads(V);
        // (batch_size, num_heads, sequence_length, head_dim)

        auto K_T = K.transpose(-2, -1);
        // (batch_size, num_heads, head_dim, sequence_length)

        auto QK_T = torch::matmul(Q, K_T);
        // (batch_size, num_heads, sequence_length, sequence_length)

        double attn_scale = 1.0 / std::sqrt(head_dim);

        auto sim_scores = QK_T * attn_scale;
        // (batch_size, num_heads, sequence_length, sequence_length)

        auto attn_mask = torch::ones(QK_T.sizes(), input_embeddings.options()).tril();
        // (batch_size, num_heads, sequence_length, sequence_length)

        sim_scores = sim_scores.masked_fill(attn_mask == 0, -std::numeric_limits<float>::infinity());

        auto attn = torch::matmul(torch::softmax(sim_scores, -1), V);
        // (batch_size, num_heads, sequence_length, head_dim)

        attn = attn.transpose(1, 2);
        // (batch_size, sequence_length, num_heads, head_dim)

        attn = attn.contiguous().view({batch_size, sequence_length, embedding_dim});
        // (batch_size, sequence_length, embedding_dim)

        attn = projection(attn);
        // (batch_size, sequence_length, embedding_dim)

        return attn;
    }
};
TORCH_MODULE(MultiHeadSelfAttention);

struct MLPImpl : torch::nn::Module {
    Config cfg;

    torch::nn::Linear lin1{nullptr};
    torch::nn::GELU gelu{nullptr};
    torch::nn::Linear lin2{nullptr};

    MLPImpl(Config cfg) : cfg(cfg) {
        lin1 = register_module("lin1", torch::nn::Linear(torch::nn::LinearOptions(cfg.model_dimension, 4 * cfg.model_dimension)));
        gelu = register_module("gelu", torch::nn::GELU());
        lin2 = register_module("lin2", torch::nn::Linear(torch::nn::LinearOptions(4 * cfg.model_dimension, cfg.model_dimension)));
    }

    torch::Tensor forward(torch::Tensor input) {
        // input:
        // (batch_size, sequence_length, embedding_dim)

        auto hidden = lin1(input);
        // (batch_size, sequence_length, 4 * embedding_dim)

        hidden = gelu(hidden);
        // (batch_size, sequence_length, 4 * embedding_dim)

        auto out = lin2(hidden);
        // (batch_size, sequence_length, embedding_dim)

        return out;
    }
};
TORCH_MODULE(MLP);

struct TransformerBlockImpl : torch::nn::Module {
    Config cfg;

    MLP mlp{nullptr};
    MultiHeadSelfAttention attn{nullptr};

    torch::nn::LayerNorm norm1{nullptr};
    torch::nn::LayerNorm norm2{nullptr};

    TransformerBlockImpl(Config cfg) : cfg(cfg) {
        attn = register_module("attention", MultiHeadSelfAttention(cfg));
        mlp = register_module("mlp", MLP(cfg));

        norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions(std::vector<int64_t>{cfg.model_dimension})));
        norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions(std::vector<int64_t>{cfg.model_dimension})));
    }

    torch::Tensor forward(torch::Tensor input_embeddings) {
        // input_embeddings:
        // (batch_size, sequence_length, embedding_dim)

        auto attn_norm = norm1(input_embeddings);
        // (batch_size, sequence_length, embedding_dim)

        auto attn_out = attn(attn_norm);
        // (batch_size, sequence_length, embedding_dim)

        auto attn_res = input_embeddings + attn_out;
        // (batch_size, sequence_length, embedding_dim)

        auto mlp_norm = norm2(attn_res);
        // (batch_size, sequence_length, embedding_dim)

        auto mlp_out = mlp(mlp_norm);
        // (batch_size, sequence_length, embedding_dim)

        auto mlp_res = attn_res + mlp_out;
        // (batch_size, sequence_length, embedding_dim)

        return mlp_res;
    }
};
TORCH_MODULE(TransformerBlock);

struct Byte : torch::nn::Module {
    Config cfg;

    CharEmbeddings token_embedding{nullptr};
    torch::nn::Embedding position_embedding{nullptr};
    std::vector<TransformerBlock> blocks;
    torch::nn::LayerNorm final_norm{nullptr};
    torch::nn::Linear vocab_projection{nullptr};

    Byte(Config cfg) : cfg(cfg) {
        token_embedding = register_module("token_embedding", CharEmbeddings(cfg));
        position_embedding = register_module("position_embedding", torch::nn::Embedding(torch::nn::EmbeddingOptions(cfg.context_window, cfg.model_dimension)));

        for (int i = 0; i < cfg.num_layers; i++) {
            auto block = TransformerBlock(cfg);
            blocks.push_back(register_module("block_" + std::to_string(i), block));
        }

        final_norm = register_module("final_norm", torch::nn::LayerNorm(torch::nn::LayerNormOptions(std::vector<int64_t>{cfg.model_dimension})));
        vocab_projection = register_module("vocab_projection", torch::nn::Linear(torch::nn::LinearOptions(cfg.model_dimension, cfg.vocab_size)));
    }

    torch::Tensor forward(torch::Tensor input_one_hots) {
        // input_one_hots:
        // (batch_size, sequence_length)

        auto embeddings = token_embedding(input_one_hots);
        // (batch_size, sequence_length, embedding_dim)

        int64_t batch_size = embeddings.size(0);
        int64_t sequence_length = embeddings.size(1);
        int64_t embedding_dim = embeddings.size(2);

        auto positions = torch::arange(sequence_length, input_one_hots.options().dtype(torch::kLong));
        // (sequence_length)

        auto positional_embeddings = position_embedding(positions);
        // (sequence_length, embedding_dim)

        auto block_layer = embeddings + positional_embeddings;
        // (batch_size, sequence_length, embedding_dim)

        for (auto& block : blocks) {
            block_layer = block(block_layer);
            // (batch_size, sequence_length, embedding_dim)
        }

        auto mlp_input = final_norm(block_layer);
        // (batch_size, sequence_length, embedding_dim)

        auto logits = vocab_projection(mlp_input);
        // (batch_size, sequence_length, vocab_size)

        return logits;
    }
};