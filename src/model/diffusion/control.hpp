#ifndef __SD_MODEL_DIFFUSION_CONTROL_HPP__
#define __SD_MODEL_DIFFUSION_CONTROL_HPP__

#include "model/common/block.hpp"
#include "model/diffusion/mmdit.hpp"

// Match main UNet's MAX_GRAPH_SIZE so SDXL ControlNet (transformer_depth={1,2,10}) fits.
#define CONTROL_NET_GRAPH_SIZE MAX_GRAPH_SIZE

/*
    =================================== ControlNet ===================================
    Reference: https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/cldm/cldm.py

*/
class ControlNetBlock : public GGMLBlock {
protected:
    SDVersion version = VERSION_SD1;
    // network hparams
    int in_channels                        = 4;
    int out_channels                       = 4;
    int hint_channels                      = 3;
    int num_res_blocks                     = 2;
    std::vector<int> attention_resolutions = {4, 2, 1};
    std::vector<int> channel_mult          = {1, 2, 4, 4};
    std::vector<int> transformer_depth     = {1, 1, 1, 1};
    int time_embed_dim                     = 1280;  // model_channels*4
    int num_heads                          = 8;
    int num_head_channels                  = -1;   // channels // num_heads
    int context_dim                        = 768;  // 1024 for VERSION_SD2, 2048 for VERSION_SDXL
    bool use_linear_projection             = false;

public:
    int model_channels  = 320;
    int adm_in_channels = 2816;  // only for VERSION_SDXL

    ControlNetBlock(SDVersion version = VERSION_SD1)
        : version(version) {
        if (sd_version_is_sd2(version)) {
            context_dim       = 1024;
            num_head_channels = 64;
            num_heads         = -1;
        } else if (sd_version_is_sdxl(version)) {
            context_dim           = 2048;
            attention_resolutions = {4, 2};
            channel_mult          = {1, 2, 4};
            transformer_depth     = {1, 2, 10};
            num_head_channels     = 64;
            num_heads             = -1;
        } else if (version == VERSION_SVD) {
            in_channels       = 8;
            out_channels      = 4;
            context_dim       = 1024;
            adm_in_channels   = 768;
            num_head_channels = 64;
            num_heads         = -1;
        }

        blocks["time_embed.0"] = std::shared_ptr<GGMLBlock>(new Linear(model_channels, time_embed_dim));
        // time_embed_1 is nn.SiLU()
        blocks["time_embed.2"] = std::shared_ptr<GGMLBlock>(new Linear(time_embed_dim, time_embed_dim));

        if (sd_version_is_sdxl(version) || version == VERSION_SVD) {
            blocks["label_emb.0.0"] = std::shared_ptr<GGMLBlock>(new Linear(adm_in_channels, time_embed_dim));
            // label_emb_1 is nn.SiLU()
            blocks["label_emb.0.2"] = std::shared_ptr<GGMLBlock>(new Linear(time_embed_dim, time_embed_dim));
        }

        // input_blocks
        blocks["input_blocks.0.0"] = std::shared_ptr<GGMLBlock>(new Conv2d(in_channels, model_channels, {3, 3}, {1, 1}, {1, 1}));

        std::vector<int> input_block_chans;
        input_block_chans.push_back(model_channels);
        int ch              = model_channels;
        int input_block_idx = 0;
        int ds              = 1;

        auto get_resblock = [&](int64_t channels, int64_t emb_channels, int64_t out_channels) -> ResBlock* {
            return new ResBlock(channels, emb_channels, out_channels);
        };

        auto get_attention_layer = [&](int64_t in_channels,
                                       int64_t n_head,
                                       int64_t d_head,
                                       int64_t depth,
                                       int64_t context_dim) -> SpatialTransformer* {
            return new SpatialTransformer(in_channels, n_head, d_head, depth, context_dim, use_linear_projection);
        };

        auto make_zero_conv = [&](int64_t channels) {
            return new Conv2d(channels, channels, {1, 1});
        };

        blocks["zero_convs.0.0"] = std::shared_ptr<GGMLBlock>(make_zero_conv(model_channels));

        blocks["input_hint_block.0"] = std::shared_ptr<GGMLBlock>(new Conv2d(hint_channels, 16, {3, 3}, {1, 1}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.2"] = std::shared_ptr<GGMLBlock>(new Conv2d(16, 16, {3, 3}, {1, 1}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.4"] = std::shared_ptr<GGMLBlock>(new Conv2d(16, 32, {3, 3}, {2, 2}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.6"] = std::shared_ptr<GGMLBlock>(new Conv2d(32, 32, {3, 3}, {1, 1}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.8"] = std::shared_ptr<GGMLBlock>(new Conv2d(32, 96, {3, 3}, {2, 2}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.10"] = std::shared_ptr<GGMLBlock>(new Conv2d(96, 96, {3, 3}, {1, 1}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.12"] = std::shared_ptr<GGMLBlock>(new Conv2d(96, 256, {3, 3}, {2, 2}, {1, 1}));
        // nn.SiLU()
        blocks["input_hint_block.14"] = std::shared_ptr<GGMLBlock>(new Conv2d(256, model_channels, {3, 3}, {1, 1}, {1, 1}));

        size_t len_mults = channel_mult.size();
        for (int i = 0; i < len_mults; i++) {
            int mult = channel_mult[i];
            for (int j = 0; j < num_res_blocks; j++) {
                input_block_idx += 1;
                std::string name = "input_blocks." + std::to_string(input_block_idx) + ".0";
                blocks[name]     = std::shared_ptr<GGMLBlock>(get_resblock(ch, time_embed_dim, mult * model_channels));

                ch = mult * model_channels;
                if (std::find(attention_resolutions.begin(), attention_resolutions.end(), ds) != attention_resolutions.end()) {
                    int n_head = num_heads;
                    int d_head = ch / num_heads;
                    if (num_head_channels != -1) {
                        d_head = num_head_channels;
                        n_head = ch / d_head;
                    }
                    std::string name = "input_blocks." + std::to_string(input_block_idx) + ".1";
                    blocks[name]     = std::shared_ptr<GGMLBlock>(get_attention_layer(ch,
                                                                                      n_head,
                                                                                      d_head,
                                                                                      transformer_depth[i],
                                                                                      context_dim));
                }
                blocks["zero_convs." + std::to_string(input_block_idx) + ".0"] = std::shared_ptr<GGMLBlock>(make_zero_conv(ch));
                input_block_chans.push_back(ch);
            }
            if (i != len_mults - 1) {
                input_block_idx += 1;
                std::string name = "input_blocks." + std::to_string(input_block_idx) + ".0";
                blocks[name]     = std::shared_ptr<GGMLBlock>(new DownSampleBlock(ch, ch));

                blocks["zero_convs." + std::to_string(input_block_idx) + ".0"] = std::shared_ptr<GGMLBlock>(make_zero_conv(ch));

                input_block_chans.push_back(ch);
                ds *= 2;
            }
        }

        // middle blocks
        int n_head = num_heads;
        int d_head = ch / num_heads;
        if (num_head_channels != -1) {
            d_head = num_head_channels;
            n_head = ch / d_head;
        }
        blocks["middle_block.0"] = std::shared_ptr<GGMLBlock>(get_resblock(ch, time_embed_dim, ch));
        blocks["middle_block.1"] = std::shared_ptr<GGMLBlock>(get_attention_layer(ch,
                                                                                  n_head,
                                                                                  d_head,
                                                                                  transformer_depth[transformer_depth.size() - 1],
                                                                                  context_dim));
        blocks["middle_block.2"] = std::shared_ptr<GGMLBlock>(get_resblock(ch, time_embed_dim, ch));

        // middle_block_out
        blocks["middle_block_out.0"] = std::shared_ptr<GGMLBlock>(make_zero_conv(ch));
    }

    ggml_tensor* resblock_forward(std::string name,
                                  GGMLRunnerContext* ctx,
                                  ggml_tensor* x,
                                  ggml_tensor* emb) {
        auto block = std::dynamic_pointer_cast<ResBlock>(blocks[name]);
        return block->forward(ctx, x, emb);
    }

    ggml_tensor* attention_layer_forward(std::string name,
                                         GGMLRunnerContext* ctx,
                                         ggml_tensor* x,
                                         ggml_tensor* context) {
        auto block = std::dynamic_pointer_cast<SpatialTransformer>(blocks[name]);
        return block->forward(ctx, x, context);
    }

    ggml_tensor* input_hint_block_forward(GGMLRunnerContext* ctx,
                                          ggml_tensor* hint,
                                          ggml_tensor* emb,
                                          ggml_tensor* context) {
        int num_input_blocks = 15;
        auto h               = hint;
        for (int i = 0; i < num_input_blocks; i++) {
            if (i % 2 == 0) {
                auto block = std::dynamic_pointer_cast<Conv2d>(blocks["input_hint_block." + std::to_string(i)]);

                h = block->forward(ctx, h);
            } else {
                h = ggml_silu_inplace(ctx->ggml_ctx, h);
            }
        }
        return h;
    }

    std::vector<ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                      ggml_tensor* x,
                                      ggml_tensor* hint,
                                      ggml_tensor* guided_hint,
                                      ggml_tensor* timesteps,
                                      ggml_tensor* context,
                                      ggml_tensor* y = nullptr) {
        // x: [N, in_channels, h, w] or [N, in_channels/2, h, w]
        // timesteps: [N,]
        // context: [N, max_position, hidden_size] or [1, max_position, hidden_size]. for example, [N, 77, 768]
        // y: [N, adm_in_channels] or [1, adm_in_channels]
        if (context != nullptr) {
            if (context->ne[2] != x->ne[3]) {
                context = ggml_repeat(ctx->ggml_ctx, context, ggml_new_tensor_3d(ctx->ggml_ctx, GGML_TYPE_F32, context->ne[0], context->ne[1], x->ne[3]));
            }
        }

        if (y != nullptr) {
            if (y->ne[1] != x->ne[3]) {
                y = ggml_repeat(ctx->ggml_ctx, y, ggml_new_tensor_2d(ctx->ggml_ctx, GGML_TYPE_F32, y->ne[0], x->ne[3]));
            }
        }

        auto time_embed_0     = std::dynamic_pointer_cast<Linear>(blocks["time_embed.0"]);
        auto time_embed_2     = std::dynamic_pointer_cast<Linear>(blocks["time_embed.2"]);
        auto input_blocks_0_0 = std::dynamic_pointer_cast<Conv2d>(blocks["input_blocks.0.0"]);
        auto zero_convs_0     = std::dynamic_pointer_cast<Conv2d>(blocks["zero_convs.0.0"]);

        auto middle_block_out = std::dynamic_pointer_cast<Conv2d>(blocks["middle_block_out.0"]);

        auto t_emb = ggml_ext_timestep_embedding(ctx->ggml_ctx, timesteps, model_channels);  // [N, model_channels]

        auto emb = time_embed_0->forward(ctx, t_emb);
        emb      = ggml_silu_inplace(ctx->ggml_ctx, emb);
        emb      = time_embed_2->forward(ctx, emb);  // [N, time_embed_dim]

        // SDXL/SVD
        if (y != nullptr) {
            auto label_embed_0 = std::dynamic_pointer_cast<Linear>(blocks["label_emb.0.0"]);
            auto label_embed_2 = std::dynamic_pointer_cast<Linear>(blocks["label_emb.0.2"]);

            auto label_emb = label_embed_0->forward(ctx, y);
            label_emb      = ggml_silu_inplace(ctx->ggml_ctx, label_emb);
            label_emb      = label_embed_2->forward(ctx, label_emb);  // [N, time_embed_dim]

            emb = ggml_add(ctx->ggml_ctx, emb, label_emb);  // [N, time_embed_dim]
        }

        std::vector<ggml_tensor*> outs;

        if (guided_hint == nullptr) {
            guided_hint = input_hint_block_forward(ctx, hint, emb, context);
        }
        outs.push_back(guided_hint);

        // input_blocks

        // input block 0
        auto h = input_blocks_0_0->forward(ctx, x);
        h      = ggml_add(ctx->ggml_ctx, h, guided_hint);
        outs.push_back(zero_convs_0->forward(ctx, h));

        // input block 1-11
        size_t len_mults    = channel_mult.size();
        int input_block_idx = 0;
        int ds              = 1;
        for (int i = 0; i < len_mults; i++) {
            int mult = channel_mult[i];
            for (int j = 0; j < num_res_blocks; j++) {
                input_block_idx += 1;
                std::string name = "input_blocks." + std::to_string(input_block_idx) + ".0";
                h                = resblock_forward(name, ctx, h, emb);  // [N, mult*model_channels, h, w]
                if (std::find(attention_resolutions.begin(), attention_resolutions.end(), ds) != attention_resolutions.end()) {
                    std::string name = "input_blocks." + std::to_string(input_block_idx) + ".1";
                    h                = attention_layer_forward(name, ctx, h, context);  // [N, mult*model_channels, h, w]
                }

                auto zero_conv = std::dynamic_pointer_cast<Conv2d>(blocks["zero_convs." + std::to_string(input_block_idx) + ".0"]);

                outs.push_back(zero_conv->forward(ctx, h));
            }
            if (i != len_mults - 1) {
                ds *= 2;
                input_block_idx += 1;

                std::string name = "input_blocks." + std::to_string(input_block_idx) + ".0";
                auto block       = std::dynamic_pointer_cast<DownSampleBlock>(blocks[name]);

                h = block->forward(ctx, h);  // [N, mult*model_channels, h/(2^(i+1)), w/(2^(i+1))]

                auto zero_conv = std::dynamic_pointer_cast<Conv2d>(blocks["zero_convs." + std::to_string(input_block_idx) + ".0"]);

                outs.push_back(zero_conv->forward(ctx, h));
            }
        }
        // [N, 4*model_channels, h/8, w/8]

        // middle_block
        h = resblock_forward("middle_block.0", ctx, h, emb);             // [N, 4*model_channels, h/8, w/8]
        h = attention_layer_forward("middle_block.1", ctx, h, context);  // [N, 4*model_channels, h/8, w/8]
        h = resblock_forward("middle_block.2", ctx, h, emb);             // [N, 4*model_channels, h/8, w/8]

        // out
        outs.push_back(middle_block_out->forward(ctx, h));
        return outs;
    }
};

/*
    =================================== SD3 ControlNet ===================================
    Reference: diffusers SD3ControlNetModel (InstantX/SD3-Controlnet-*)

    A short MMDiT: the patch embedding of the noisy latent plus pos_embed_input(control latent) runs through
    `depth` joint blocks, none of them pre-only, and every block's image stream goes through the
    controlnet_blocks.i projection to give one residual for the main MMDiT. The tensors keep the MMDiT names
    under the runner prefix ("controlnet.").

    Without joint attention (joint_attention_dim None, no context_embedder) the ControlNet never sees the text:
    every block is only the image stream, joint_blocks.i.x_block, self-attending over the image tokens.

    The inpainting ControlNet (alimama-creative/SD3-Controlnet-Inpainting, extra_conditioning_channels 1) takes
    a 17-channel hint: the latent of the masked image and 1 - mask at the latent size.
*/
struct SD3ControlNetAttnBlock : public GGMLBlock {
    // diffusers SD3SingleTransformerBlock as the controlnet-union export has it: no feed-forward, so of the six
    // adaLN chunks only shift, scale and gate of the attention are read
    int64_t num_heads;

    SD3ControlNetAttnBlock(int64_t hidden_size, int64_t num_heads, const std::string& qk_norm)
        : num_heads(num_heads) {
        blocks["norm1"]              = std::make_shared<LayerNorm>(hidden_size, 1e-06f, false);
        blocks["attn"]               = std::make_shared<SelfAttention>(hidden_size, num_heads, qk_norm, true);
        blocks["adaLN_modulation.1"] = std::make_shared<Linear>(hidden_size, 6 * hidden_size);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* c) {
        // x: [N, n_token, hidden_size]
        // c: [N, hidden_size]
        auto norm1              = std::dynamic_pointer_cast<LayerNorm>(blocks["norm1"]);
        auto attn               = std::dynamic_pointer_cast<SelfAttention>(blocks["attn"]);
        auto adaLN_modulation_1 = std::dynamic_pointer_cast<Linear>(blocks["adaLN_modulation.1"]);

        auto m     = adaLN_modulation_1->forward(ctx, ggml_silu(ctx->ggml_ctx, c));  // [N, 6 * hidden_size]
        auto m_vec = ggml_ext_chunk(ctx->ggml_ctx, m, 6, 0);
        auto gate  = ggml_reshape_3d(ctx->ggml_ctx, m_vec[2], m_vec[2]->ne[0], 1, m_vec[2]->ne[1]);  // [N, 1, hidden_size]

        auto attn_out = attn->forward(ctx, modulate(ctx, norm1->forward(ctx, x), m_vec[0], m_vec[1]));
        return ggml_add(ctx->ggml_ctx, x, ggml_mul(ctx->ggml_ctx, attn_out, gate));
    }
};

class SD3ControlNetBlock : public MMDiT {
public:
    bool joint_attention;
    int64_t hint_channels;

    static bool detect_joint_attention(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
        return tensor_storage_map.find(prefix + ".context_embedder.weight") != tensor_storage_map.end();
    }

    static int64_t detect_hint_channels(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
        auto it = tensor_storage_map.find(prefix + ".pos_embed_input.proj.weight");
        return it != tensor_storage_map.end() && it->second.n_dims == 4 ? it->second.ne[2] : 16;
    }

    static MMDiTConfig detect_config(const String2TensorStorage& tensor_storage_map, const std::string& prefix) {
        MMDiTConfig config = MMDiTConfig::detect_from_weights(tensor_storage_map, prefix);
        // detect_from_weights never goes below its default depth of 24 (SD3 Medium)
        const std::string block_prefix = prefix + ".joint_blocks.";
        config.depth                   = 0;
        for (const auto& [name, tensor_storage] : tensor_storage_map) {
            if (starts_with(name, block_prefix)) {
                config.depth = std::max<int64_t>(config.depth, atoi(name.c_str() + block_prefix.size()) + 1);
            }
        }
        return config;
    }

    explicit SD3ControlNetBlock(MMDiTConfig config = {}, bool joint_attention = true, int64_t hint_channels = 16)
        : MMDiT(config), joint_attention(joint_attention), hint_channels(hint_channels) {
        // MMDiT derives the head count from its depth (24 heads for the 24-block SD3 Medium); the ControlNet
        // is shallower but keeps the 64-dim heads
        int64_t num_heads = config.hidden_size / 64;
        blocks.erase("final_layer");
        if (!joint_attention) {
            blocks.erase("context_embedder");
        }
        for (int i = 0; i < config.depth; i++) {
            const std::string block = "joint_blocks." + std::to_string(i);
            blocks.erase(block);
            if (joint_attention) {
                blocks[block] = std::make_shared<JointBlock>(config.hidden_size, num_heads, config.mlp_ratio, config.qk_norm, true);
            } else {
                blocks[block + ".x_block"] = std::make_shared<SD3ControlNetAttnBlock>(config.hidden_size, num_heads, config.qk_norm);
            }
            blocks["controlnet_blocks." + std::to_string(i)] = std::make_shared<Linear>(config.hidden_size, config.hidden_size);
        }
        blocks["pos_embed_input"] = std::make_shared<PatchEmbed>(config.input_size,
                                                                 config.patch_size,
                                                                 hint_channels,
                                                                 config.hidden_size,
                                                                 true);
    }

    std::vector<ggml_tensor*> forward(GGMLRunnerContext* ctx,
                                      ggml_tensor* x,
                                      ggml_tensor* hint,
                                      ggml_tensor* guided_hint,
                                      ggml_tensor* t,
                                      ggml_tensor* context,
                                      ggml_tensor* y) {
        // x: [N, C, H, W] noisy latent
        // hint: [N, C, H, W] control latent, VAE mean * scaling_factor (inpainting: masked image latent, 1 - mask)
        // guided_hint: pos_embed_input(hint) of an earlier call, [N, H*W/4, hidden_size], or nullptr
        // t: [N, ]
        // context: [N, L, context_size], unused without joint attention
        // y: [N, adm_in_channels]
        // return: {pos_embed_input(hint), residual 0, ..., residual depth-1}, each [N, H*W/4, hidden_size]
        auto x_embedder      = std::dynamic_pointer_cast<PatchEmbed>(blocks["x_embedder"]);
        auto t_embedder      = std::dynamic_pointer_cast<TimestepEmbedder>(blocks["t_embedder"]);
        auto y_embedder      = std::dynamic_pointer_cast<VectorEmbedder>(blocks["y_embedder"]);
        auto pos_embed_input = std::dynamic_pointer_cast<PatchEmbed>(blocks["pos_embed_input"]);

        int64_t W = x->ne[0];
        int64_t H = x->ne[1];

        x = ggml_add(ctx->ggml_ctx, x_embedder->forward(ctx, x), cropped_pos_embed(ctx->ggml_ctx, H, W));

        // force_zeros_for_pooled_projection: the InstantX ControlNets were trained with zero pooled embeddings
        GGML_ASSERT(y != nullptr);
        auto c = t_embedder->forward(ctx, t);
        c      = ggml_add(ctx->ggml_ctx, c, y_embedder->forward(ctx, ggml_scale(ctx->ggml_ctx, y, 0.f)));

        if (joint_attention) {
            auto context_embedder = std::dynamic_pointer_cast<Linear>(blocks["context_embedder"]);
            context               = context_embedder->forward(ctx, context);
        }

        if (guided_hint == nullptr) {
            guided_hint = pos_embed_input->forward(ctx, hint);
        }
        x = ggml_add(ctx->ggml_ctx, x, guided_hint);

        std::vector<ggml_tensor*> outs = {guided_hint};
        for (int i = 0; i < config.depth; i++) {
            const std::string block = "joint_blocks." + std::to_string(i);
            auto controlnet_block   = std::dynamic_pointer_cast<Linear>(blocks["controlnet_blocks." + std::to_string(i)]);

            if (joint_attention) {
                auto context_x = std::dynamic_pointer_cast<JointBlock>(blocks[block])->forward(ctx, context, x, c);
                context        = context_x.first;
                x              = context_x.second;
            } else {
                x = std::dynamic_pointer_cast<SD3ControlNetAttnBlock>(blocks[block + ".x_block"])->forward(ctx, x, c);
            }
            outs.push_back(controlnet_block->forward(ctx, x));
        }
        return outs;
    }
};

struct ControlNet : public GGMLRunner {
    SDVersion version = VERSION_SD1;
    ControlNetBlock control_net;
    std::shared_ptr<SD3ControlNetBlock> sd3_control_net;
    std::string weight_prefix;

    std::vector<ggml_tensor*> control_outputs_ggml;
    ggml_tensor* guided_hint_output_ggml = nullptr;
    std::vector<sd::Tensor<float>> controls;
    bool guided_hint_cached = false;

    static const char* guided_hint_cache_name() {
        return "controlnet.guided_hint";
    }

    ControlNet(ggml_backend_t backend,
               const String2TensorStorage& tensor_storage_map      = {},
               SDVersion version                                   = VERSION_SD1,
               const std::string& prefix                           = "",
               std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager), version(version), control_net(version), weight_prefix(prefix) {
        if (sd_version_is_sd3(version)) {
            sd3_control_net = std::make_shared<SD3ControlNetBlock>(SD3ControlNetBlock::detect_config(tensor_storage_map, prefix),
                                                                   SD3ControlNetBlock::detect_joint_attention(tensor_storage_map, prefix),
                                                                   SD3ControlNetBlock::detect_hint_channels(tensor_storage_map, prefix));
            sd3_control_net->init(params_ctx, tensor_storage_map, prefix);
        } else {
            control_net.init(params_ctx, tensor_storage_map, prefix);
        }
    }

    ~ControlNet() override {
        free_control_ctx();
    }

    void free_control_ctx() {
        guided_hint_output_ggml = nullptr;
        guided_hint_cached      = false;
        control_outputs_ggml.clear();
        controls.clear();
        free_cache_ctx_and_buffer();
    }

    std::string get_desc() override {
        return "control_net";
    }

    // channels of the SD3 ControlNet hint (16, or 17 for inpainting); 0 for the UNet ControlNets
    int64_t sd3_hint_channels() const {
        return sd3_control_net ? sd3_control_net->hint_channels : 0;
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (sd3_control_net) {
            sd3_control_net->get_param_tensors(tensors, weight_prefix);
        } else {
            control_net.get_param_tensors(tensors, weight_prefix);
        }
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor,
                             const sd::Tensor<float>& hint_tensor,
                             const sd::Tensor<float>& timesteps_tensor,
                             const sd::Tensor<float>& context_tensor = {},
                             const sd::Tensor<float>& y_tensor       = {}) {
        ggml_cgraph* gf = new_graph_custom(CONTROL_NET_GRAPH_SIZE);

        ggml_tensor* x         = make_input(x_tensor);
        ggml_tensor* hint      = nullptr;
        ggml_tensor* timesteps = make_input(timesteps_tensor);
        ggml_tensor* context   = make_optional_input(context_tensor);
        ggml_tensor* y         = make_optional_input(y_tensor);

        guided_hint_output_ggml = nullptr;
        control_outputs_ggml.clear();

        ggml_tensor* guided_hint_input = nullptr;
        if (guided_hint_cached) {
            guided_hint_input = get_cache_tensor_by_name(guided_hint_cache_name());
            if (guided_hint_input == nullptr) {
                guided_hint_cached = false;
            }
        }
        if (guided_hint_input == nullptr) {
            hint = make_input(hint_tensor);
        }

        auto runner_ctx = get_context(gf);

        auto outs = sd3_control_net ? sd3_control_net->forward(&runner_ctx,
                                                               x,
                                                               hint,
                                                               guided_hint_input,
                                                               timesteps,
                                                               context,
                                                               y)
                                    : control_net.forward(&runner_ctx,
                                                          x,
                                                          hint,
                                                          guided_hint_input,
                                                          timesteps,
                                                          context,
                                                          y);

        if (guided_hint_input == nullptr && !outs.empty()) {
            guided_hint_output_ggml = outs[0];
            ggml_set_output(guided_hint_output_ggml);
            runner_ctx.persist_cache_tensor(guided_hint_cache_name(), guided_hint_output_ggml);
        }

        control_outputs_ggml.reserve(outs.size() > 0 ? outs.size() - 1 : 0);
        for (size_t i = 1; i < outs.size(); i++) {
            ggml_tensor* control_output = outs[i];
            ggml_set_output(control_output);
            ggml_build_forward_expand(gf, control_output);
            control_outputs_ggml.push_back(control_output);
        }

        return gf;
    }

    std::optional<std::vector<sd::Tensor<float>>> compute(int n_threads,
                                                          const sd::Tensor<float>& x,
                                                          const sd::Tensor<float>& hint,
                                                          const sd::Tensor<float>& timesteps,
                                                          const sd::Tensor<float>& context = {},
                                                          const sd::Tensor<float>& y       = {}) {
        // x: [N, in_channels, h, w]
        // timesteps: [N, ]
        // context: [N, max_position, hidden_size]([N, 77, 768]) or [1, max_position, hidden_size]
        // y: [N, adm_in_channels] or [1, adm_in_channels]
        auto get_graph = [&]() -> ggml_cgraph* {
            return build_graph(x, hint, timesteps, context, y);
        };

        auto read_outputs = [&]() {
            controls.clear();
            controls.reserve(control_outputs_ggml.size());
            for (ggml_tensor* control : control_outputs_ggml) {
                auto control_host = restore_trailing_singleton_dims(sd::make_sd_tensor_from_ggml<float>(control), 4);
                if (control_host.empty()) {
                    return false;
                }
                controls.push_back(std::move(control_host));
            }
            return true;
        };
        auto compute_result = GGMLRunner::compute(get_graph, n_threads, false, true, read_outputs);
        control_outputs_ggml.clear();
        guided_hint_output_ggml = nullptr;
        if (!compute_result.has_value()) {
            controls.clear();
            return std::nullopt;
        }
        guided_hint_cached = get_cache_tensor_by_name(guided_hint_cache_name()) != nullptr;
        return controls;
    }
};

#endif  // __SD_MODEL_DIFFUSION_CONTROL_HPP__
