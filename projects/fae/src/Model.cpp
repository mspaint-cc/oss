//
// Created by Dottik on 24/12/2026.
//
#include "Model.hpp"

#include <Ct/Serialize.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <stdexcept>

namespace Fae {
    using Ct::Tensor;

    static constexpr float kMasked = -1.0e4f;
    static constexpr std::int64_t kRunawaySteps = 256; // beam stop for a name that never emits EOS
    static constexpr std::int64_t kDecoderWindow = 16; // prefix rows a decoder step attends, itself included
    // Fae-1 and Fae-2 predate these: their checkpoints set neither "view" nor "function_read" and keep the old sizes.
    static constexpr float kDecoderPartRms = 1.0f, kDecoderSumRms = 1.0f;
    static constexpr float kLegacyPartRms = 0.075f, kLegacySumRms = 0.13f, kDecoderSizeStep = 8.0f;
    static constexpr float kGainScale = 16.0f; // learned log gains are stored this much smaller
    static constexpr std::int64_t kStructurePairs = 4;

    // Writers into the residual stream; a later loop pass reads each kind of the previous pass separately.
    enum Kind : std::size_t { kIn, kTap, kConv, kAttention, kMlp, kStack, kKinds };

    static std::string Join(const std::string &head, const std::string &tail) { return head + "." + tail; }

    // structure_pairs: the two structure fields a pair row joins and how many values of each it tells apart. A local
    // pair is read only where the word is a local (first code nonzero).
    struct StructurePair {
        std::size_t first, second;
        std::int64_t firsts, seconds;
        bool local;
    };
    static constexpr std::array<StructurePair, kStructurePairs> kStructurePairKeys{{
        {13, 12, 16, 12, false}, // role before, role after
        {19, 20, 9, 10, true},   // declaration kind, initializer
        {4, 5, 16, 16, true},    // which use, of how many
        {1, 15, 8, 8, false},    // function depth, loop depth
    }};

    // Rows of the fine structure table that no field's code reaches, in table order; the pairs live in them.
    static const std::vector<std::int64_t> &UnreachableStructureRows() {
        static const std::vector<std::int64_t> rows = [] {
            constexpr std::array<std::int64_t, kStructureFields> codes{48, 48, 48, 48, 48, 48, 48, 48, 2,  48, 48,
                                                                       48, 12, 16, 48, 48, 16, 12, 16, 9,  10, 64};
            std::vector<std::int64_t> free;
            for (std::int64_t field = 0; field < kStructureFields; ++field) {
                for (std::int64_t code = codes[static_cast<std::size_t>(field)]; code < kStructureFineBuckets; ++code) {
                    free.push_back(field * kStructureFineBuckets + code);
                }
            }
            return free;
        }();
        return rows;
    }

    // Each block's row summed over the blocks of the group it reads: `member` [windows, groups, blocks], `reader` its transpose.
    static Tensor OverGroup(const Tensor &member, const Tensor &reader, const Tensor &rows) {
        const std::int64_t blocks = rows.Size(0), width = rows.Size(1), windows = member.Size(0);
        return reader.MatMul(member.MatMul(rows.Reshape({windows, blocks / windows, width}))).Reshape({blocks, width});
    }

    // Tensors by name, moved to the device as they are taken.
    class Weights {
      public:
        Weights(std::vector<std::pair<std::string, Tensor>> stored, Ct::Device device, std::int64_t bits, std::int64_t group)
            : device_(device), bits_(bits), group_(group) {
            for (auto &[name, tensor] : stored) {
                stored_.emplace(std::move(name), std::move(tensor));
            }
        }

        // Undefined when the checkpoint has no such tensor.
        Tensor Find(const std::string &name) {
            const auto found = stored_.find(name);
            if (found == stored_.end()) {
                return {};
            }
            const Ct::Shape shape = found->second.ShapeVec();
            Tensor tensor = Tensor::FromData(shape, found->second.Data(), device_);
            parameters_ += tensor.Numel();
            stored_.erase(found);
            return shape.size() == 2 && bits_ > 0 ? Quantize(tensor, shape) : tensor;
        }

        Tensor Take(const std::string &name) {
            Tensor tensor = Find(name);
            if (!tensor.Defined()) {
                throw std::runtime_error("checkpoint lacks tensor " + name);
            }
            return tensor;
        }

        std::vector<std::string> Unread() const {
            std::vector<std::string> names;
            for (const auto &[name, tensor] : stored_) {
                names.push_back(name);
            }
            return names;
        }

        std::int64_t Parameters() const { return parameters_; }

      private:
        // The trained weights only mean what they did on the grid they were fake-quantized to: per group of each row.
        Tensor Quantize(const Tensor &tensor, const Ct::Shape &shape) const {
            if (shape[0] == 0 || shape[1] == 0) {
                return tensor;
            }
            const std::int64_t groups = group_ > 0 && shape[1] % group_ == 0 ? shape[0] * shape[1] / group_ : shape[0];
            return tensor.Reshape({groups, shape[0] * shape[1] / groups}).QuantizeRowsAbsMax(static_cast<float>((1 << (bits_ - 1)) - 1)).Reshape(shape);
        }

        std::map<std::string, Tensor> stored_;
        Ct::Device device_;
        std::int64_t bits_, group_, parameters_ = 0;
    };

    struct Stack {
        Tensor gain, conv, mix;
    };

    struct Layer {
        bool global = false;
        std::string name;
        Tensor attention_gain, mlp_gain, query, key, value, output, up, down;
        Tensor tap_gain, tap_pool, tap_feature, feature_select, conv_gain, conv, feature_map, scope_mix, rope_mix, tap_mix;
        Tensor temperature, function_gain;
        Tensor writes[kKinds]; // write_norm scales, per writer
        std::vector<Stack> stacks;
    };

    struct DecoderBlock {
        Tensor query_norm, key_norm, query, key, value, output, mlp_norm, up, down;
    };

    struct DecoderEntry {
        Tensor norm, up, down;
    };

    // Lists of rows pooled in power-of-two width classes, so a long list does not pad every short one.
    struct Groups {
        std::vector<Ct::RowIndex> index, members;
        std::vector<Tensor> weights, mask;
        Ct::RowIndex order;
        Tensor present;
    };

    // The windows encoded together, each padded to `per` tokens; token and local numbers run across them.
    struct Batch {
        std::int64_t windows = 1, per = 0, tokens = 0, locals = 0;
        Tensor near, function_member, function_reader, in_function, grown;
        std::vector<std::int64_t> local_identity, local_window; // per local, its row of `identities` and its window
        Ct::RowIndex pieces, kinds, identities, roles, structure, flow, engram, token_locals, scope_rows, first_uses, background_rows, use_offsets;
        Tensor structure_weights, flow_weights, engram_weights, token_weights, scope_table, window_mask, key_keep;
        Groups occurrences, features, background;
        std::vector<Groups> copy_pieces; // per window, as are the two below
        std::vector<Ct::RowIndex> copy_map;
        std::vector<Tensor> cross_mask;
        std::vector<const std::vector<Anchor> *> anchors;
    };

    struct Steps {
        std::int64_t count = 0, anchors = 0;
        Ct::RowIndex self_local, self_previous, self_position, self_keys, self_row, anchor_kind, anchor_gate, anchor_step;
        std::vector<Ct::RowIndex> before;
        std::vector<Tensor> before_keep;
        Ct::RowIndex self_identity;
        Tensor self_mask, anchor_rows, anchor_cols;
        std::vector<std::pair<std::int64_t, std::int64_t>> segments; // runs of one window's rows: window, rows
    };

    // What a later loop pass reads of the one before it.
    struct Loop {
        std::int64_t pass = 0;
        std::vector<Tensor> writes; // per live kind
    };

    struct Model::State {
        Ct::Device device;
        Config config;
        Vocab vocab;
        std::int64_t width = 0, heads = 0, head = 0, block = 0, context = 0, vocabulary = 0, parameters = 0;

        Tensor pieces, kinds, identities, positions, roles, flow_table, structure_table, engram_table, engram_up;
        Tensor input_gain, input_center, neighbour_center, input_mix_up, input_mix_down, feature_table, final_gain, final_scale;
        std::vector<Tensor> neighbour_mix, neighbour_shift;
        std::vector<Layer> layers;
        std::map<std::string, Tensor> gates, shifts, role_shifts;
        std::vector<Kind> loop_kinds;
        std::vector<std::int64_t> piece_roles;

        Tensor pool_query, summary_again_query, summary_again_use, summary_mlp_up, summary_mlp_down, summary_background_query, summary_background_gain,
            summary_rope_gain, summary_turns;
        std::vector<Tensor> summary_query, summary_use;

        Tensor step_positions, decoder_gain, decoder_up, decoder_down, state_gain, logit_bias, anchor_bias, anchor_gain;
        Tensor decoder_attention_gain, decoder_query, decoder_key, decoder_value, decoder_output, null_key, null_value;
        Tensor copy_query, copy_key, copy_key_bias, decoder_mix_up, decoder_mix_down, decoder_conv_gain, decoder_size_gain;
        std::vector<Tensor> decoder_part_gain, decoder_conv;
        std::vector<DecoderEntry> decoder_entry;
        std::vector<DecoderBlock> looped_blocks, out_blocks;

        Tensor vocab_mask, head_blocks, stacked_blocks, eye, rope_cos, rope_sin;
        Tensor output_pieces, decoder_output_map, decoder_identity_gain;
        std::vector<Tensor> decoder_loop_gate; // per later decoder pass
        bool legacy = true;

        void Build(Weights &weights);
        Groups Group(const std::vector<std::vector<std::int64_t>> &lists, const std::vector<std::int64_t> &fallback, std::int64_t rows) const;
        Batch Prepare(std::span<const Sample> samples) const;

        Tensor Gather(const Tensor &source, const Groups &groups, std::int64_t columns, const Tensor &query) const;
        Tensor GatherBy(const Tensor &source, const Groups &groups, std::int64_t columns, const Tensor &queries) const;
        Tensor NormShift(const Tensor &value, const Tensor &gain, const std::string &name, const Batch *batch, const Tensor &post = Tensor()) const;
        Tensor Rope(const Tensor &rows) const { return rope_cos.Defined() ? rows.Rope(rope_cos, rope_sin) : rows; }
        Tensor ScopeTurn(const Layer &layer, const Batch &batch) const;
        Tensor CrossRead(const Loop &loop, const std::string &gate) const;
        Tensor Attention(const Layer &layer, const Batch &batch, const Tensor &normed) const;
        void Run(const Layer &layer, const Batch &batch, Tensor &x, std::vector<Tensor> *tracked, const Loop *loop) const;
        Tensor Embed(const Batch &batch) const;
        Tensor Encode(const Batch &batch) const;
        Tensor Summarize(const Tensor &stream, const Batch &batch) const;
        std::vector<Tensor> DecoderMemory(const Tensor &stream, const Batch &batch) const;
        Steps PrepareSteps(const std::vector<std::int64_t> &local, const std::vector<std::span<const std::int64_t>> &prefixes, const Batch &batch) const;
        Tensor Logits(const Tensor &states, const Steps &steps, const std::vector<Tensor> &memory) const;
    };

    static std::string PercentDecode(const std::string &text) {
        std::string out;
        for (std::size_t at = 0; at < text.size(); ++at) {
            if (text[at] == '%' && at + 2 < text.size()) {
                if (!std::isxdigit(static_cast<unsigned char>(text[at + 1])) || !std::isxdigit(static_cast<unsigned char>(text[at + 2]))) {
                    throw std::runtime_error("checkpoint has a bad percent escape");
                }
                out.push_back(static_cast<char>(std::stoi(text.substr(at + 1, 2), nullptr, 16)));
                at += 2;
            } else {
                out.push_back(text[at]);
            }
        }
        return out;
    }

    static Config ReadConfig(const nlohmann::json &stored) {
        // Keys this engine implements or that change nothing at inference; any other key must be off.
        static const std::set<std::string> known{
            "anchor_bias",
            "attention_pool",
            "block",
            "block_scopes",
            "canvas_rounds",
            "cards",
            "decoder_identity",
            "decoder_loop",
            "decoder_output_map",
            "drop_attn",
            "drop_tap",
            "function_read",
            "global_temperature",
            "kind_residual",
            "line_separator",
            "mlm_copy",
            "output_table",
            "structure_pairs",
            "view",
            "window_locals",
            "canvas_sections",
            "canvas_separable",
            "canvas_width",
            "category_marks",
            "channel_groups",
            "context",
            "conv_stack",
            "conv_stack_kernel",
            "copy_path",
            "decoder_attention",
            "decoder_conv",
            "decoder_in",
            "decoder_input_norm",
            "decoder_mixer",
            "decoder_null",
            "decoder_out",
            "decoder_passes",
            "decoder_self",
            "engram_buckets",
            "engram_general",
            "engram_scaled",
            "engram_width",
            "feature_context",
            "feature_general",
            "feature_pool",
            "feature_slots",
            "feature_width",
            "features",
            "final_scale",
            "fourier_sharpness",
            "global_at",
            "global_every",
            "global_last",
            "global_rope",
            "heads",
            "hidden",
            "identities",
            "input_center",
            "input_flow",
            "input_mixer",
            "input_neighbours",
            "input_norm",
            "layer_kv",
            "layers",
            "learned_features",
            "linear_global",
            "logit_bias",
            "loop_cross",
            "loop_faded",
            "loop_first",
            "loop_hidden",
            "loop_inputs",
            "loop_last",
            "loop_passes",
            "max_parts",
            "mlm_draft",
            "multi_channel_mixer",
            "narrow_layers",
            "neighbour_center",
            "norm_shift",
            "occurrences",
            "plain_mix",
            "position_table",
            "qat_bits",
            "qat_group",
            "role_shift",
            "scope_graded",
            "scope_rotation",
            "structure_absent",
            "structure_codes",
            "summary_again",
            "summary_background",
            "summary_mlp",
            "summary_queries",
            "summary_rope",
            "variable_taps",
            "vocabulary",
            "width",
            "window_rope",
            "write_norm",
            "yoco"
        };
        Config config;
        for (const auto &[key, value] : stored.items()) {
            const bool off = value.is_string() ? value.get<std::string>().empty() : value.get<std::int64_t>() == 0;
            if (!known.contains(key) && !off) {
                throw std::runtime_error("checkpoint needs unsupported feature " + key);
            }
            if (value.is_number_integer()) {
                config.values.emplace(key, value.get<std::int64_t>());
            }
        }
        for (const char *required : {"yoco", "linear_global", "multi_channel_mixer", "plain_mix", "learned_features"}) {
            if (config.Get(required) != 1) {
                throw std::runtime_error(std::string("checkpoint needs unsupported architecture: ") + required + " is not 1");
            }
        }
        config.values["legacy_forms"] = !stored.contains("function_read") && !stored.contains("view");
        return config;
    }

    void Model::State::Build(Weights &weights) {
        const std::int64_t count = config.Get("layers"), stacks = config.Get("conv_stack");
        const std::int64_t passes = config.Get("loop_passes", 1), first = config.Get("loop_first"), last = config.Get("loop_last");
        const bool looped = passes > 1;
        const bool roled = config.Get("role_shift") > 0;
        legacy = config.Get("legacy_forms") > 0;

        pieces = weights.Take("pieces");
        identities = weights.Take("identities");
        kinds = weights.Take("kinds");
        if (const std::int64_t marks = config.Get("category_marks"); marks > 0) {
            // Fixed one-hot marks in place of the learned kinds: continuation, string and word each own a channel.
            const std::int64_t rows = kinds.Size(0);
            std::vector<float> values(static_cast<std::size_t>(rows * width), 0.0f);
            for (std::int64_t kind = 1; kind < rows; ++kind) {
                if (kind != kPieceEos + 1) {
                    const std::int64_t channel = kind == 2 ? 0 : kind == 1 ? 1 : kind - 2;
                    if (channel < width) {
                        values[static_cast<std::size_t>(kind * width + channel)] = static_cast<float>(marks) * 0.01f;
                    }
                }
            }
            const Tensor fixed = Tensor::FromData({rows, width}, std::move(values), device);
            kinds = config.Get("kind_residual") > 0 ? fixed + kinds : fixed;
        } else if (roled) {
            roles = weights.Take("roles");
        }
        positions = weights.Find("positions");
        flow_table = weights.Find("input_flow");
        structure_table = weights.Find("structure_table");
        if (config.Get("engram_buckets") > 0) {
            engram_table = weights.Take("engram.table");
            engram_up = weights.Take("engram.up");
        }
        input_gain = weights.Find("input_gain");
        input_center = weights.Find("input_center");
        if (const std::int64_t reach = config.Get("input_neighbours"); reach > 0) {
            const std::int64_t taps = 2 * reach + 1;
            for (std::int64_t tap = 0; tap < taps; ++tap) {
                if (tap == reach) {
                    continue;
                }
                std::vector<float> one(static_cast<std::size_t>(width * taps), 0.0f);
                for (std::int64_t channel = 0; channel < width; ++channel) {
                    one[static_cast<std::size_t>(channel * taps + tap)] = 1.0f;
                }
                neighbour_shift.push_back(Tensor::FromData({width, taps}, std::move(one), device));
                neighbour_mix.push_back(weights.Take("input_neighbour." + std::to_string(neighbour_mix.size())));
            }
            neighbour_center = weights.Find("input_neighbour.center");
        }
        input_mix_up = weights.Find("input_mix.up");
        input_mix_down = weights.Find("input_mix.down");
        if (config.Get("features") > 0) {
            feature_table = weights.Take("feature_table");
        }
        final_gain = weights.Take("final_gain");
        final_scale = weights.Find("final_scale");

        const auto shifted = [&](const std::string &gain, bool trunk) {
            if (config.Get("norm_shift") > 0) {
                shifts.emplace(gain, weights.Take(gain + ".shift"));
            }
            if (trunk && roled) {
                role_shifts.emplace(gain, weights.Take(gain + ".role"));
            }
        };
        shifted("final_gain", true);

        std::set<Kind> live{kIn};
        for (std::int64_t at = 0; at < count; ++at) {
            Layer &layer = layers.emplace_back();
            layer.name = "layer" + std::to_string(at);
            const auto take = [&](const char *part) { return weights.Take(Join(layer.name, part)); };
            const auto find = [&](const char *part) { return weights.Find(Join(layer.name, part)); };
            const auto gain = [&](const char *part) {
                Tensor tensor = take(part);
                shifted(Join(layer.name, part), true);
                return tensor;
            };
            layer.global = at == 0 || (config.Get("global_last") > 0 && at == count - 1) || (config.Get("global_at") > 0 && at == config.Get("global_at"));
            // A dropped sub-block has no weights, but the checkpoint still lists its gain's shifts.
            const auto dropped = [&](const char *part) {
                weights.Find(Join(layer.name, part));
                weights.Find(Join(layer.name, part) + ".shift");
                weights.Find(Join(layer.name, part) + ".role");
            };
            if (config.Get("drop_attn") >> at & 1) {
                dropped("attention_gain");
            } else {
                layer.attention_gain = gain("attention_gain");
                layer.query = take("query");
                layer.key = take("key");
                layer.value = take("value");
                layer.output = take("output");
            }
            layer.mlp_gain = gain("mlp_gain");
            layer.up = take("up");
            layer.down = take("down");
            if (config.Get("drop_tap") >> at & 1) {
                dropped("tap_gain");
            }
            layer.tap_pool = find("tap_pool");
            if (layer.tap_pool.Defined()) {
                layer.tap_gain = gain("tap_gain");
                layer.tap_feature = find("tap_feature");
                layer.feature_select = find("feature_select");
            }
            layer.conv = find("conv");
            if (layer.conv.Defined()) {
                layer.conv_gain = gain("conv_gain");
            }
            layer.feature_map = find("feature_map");
            layer.temperature = find("temperature");
            layer.function_gain = find("function_gain");
            layer.scope_mix = weights.Find("scope_mix." + layer.name);
            layer.rope_mix = weights.Find("rope_mix." + layer.name);
            layer.tap_mix = find("tap_mix");
            layer.writes[kTap] = find("tap_write");
            layer.writes[kConv] = find("conv_write");
            layer.writes[kAttention] = find("attn_write");
            layer.writes[kMlp] = find("mlp_write");
            for (std::int64_t block_at = 0; block_at < stacks; ++block_at) {
                const std::string name = Join(layer.name, "stack" + std::to_string(block_at));
                if (Tensor conv = weights.Find(name + ".conv"); conv.Defined()) {
                    layer.stacks.push_back({weights.Take(name + ".gain"), conv, weights.Take(name + ".mix")});
                    shifted(name + ".gain", true);
                }
            }
            if (looped && at <= last) {
                if (layer.tap_pool.Defined()) {
                    live.insert(kTap);
                }
                if (layer.conv.Defined()) {
                    live.insert(kConv);
                }
                live.insert({kAttention, kMlp});
                if (!layer.stacks.empty()) {
                    live.insert(kStack);
                }
            }
        }
        loop_kinds.assign(live.begin(), live.end());

        if (looped) {
            for (std::int64_t pass = 1; pass < passes; ++pass) {
                const std::string name = "loop" + std::to_string(pass) + ".gate";
                gates.emplace(name, weights.Take(name));
            }
            for (std::int64_t at = first; at <= last; ++at) {
                const Layer &layer = layers[static_cast<std::size_t>(at)];
                if (config.Get("loop_cross") > 0) {
                    const std::string name = "loop.cross" + std::to_string(at) + ".gate";
                    gates.emplace(name, weights.Take(name));
                }
                if (config.Get("loop_inputs") <= 0) {
                    continue;
                }
                std::vector<std::string> sites{"attention", "mlp"};
                if (layer.tap_pool.Defined()) {
                    sites.emplace_back("tap");
                }
                if (layer.conv.Defined()) {
                    sites.emplace_back("conv");
                }
                for (std::size_t stack = 0; stack < layer.stacks.size(); ++stack) {
                    sites.push_back("stack" + std::to_string(stack));
                }
                for (const std::string &site : sites) {
                    const std::string key = Join(layer.name, site) + ".gate";
                    for (std::int64_t pass = 1; pass < passes; ++pass) {
                        const std::string name = "loop.pass" + std::to_string(pass) + "." + key;
                        gates.emplace(name, weights.Take(name));
                    }
                    gates.emplace("loop.read." + key, weights.Take("loop.read." + key));
                }
            }
        }

        if (config.Get("attention_pool") > 0) {
            pool_query = weights.Take("pool_query");
        }
        if (const std::int64_t queries = config.Get("summary_queries"); queries > 0) {
            for (std::int64_t at = 0; at < queries; ++at) {
                summary_query.push_back(weights.Take("summary.query." + std::to_string(at)));
            }
            for (std::int64_t at = 0; at <= queries; ++at) {
                summary_use.push_back(weights.Take("summary.use." + std::to_string(at)));
            }
        }
        if (config.Get("summary_again") > 0) {
            summary_again_query = weights.Take("summary.again.query");
            summary_again_use = weights.Take("summary.again.use");
        }
        if (config.Get("summary_mlp") > 0) {
            summary_mlp_up = weights.Take("summary.mlp.up");
            summary_mlp_down = weights.Take("summary.mlp.down");
        }
        if (config.Get("summary_background") > 0) {
            summary_background_query = weights.Take("summary.background.query");
            summary_background_gain = weights.Take("summary.background.gain");
            // norm_shift covers every ".gain" tensor, this one included, though it is not a norm gain.
            weights.Find("summary.background.gain.shift");
            weights.Find("summary.background.gain.role");
        }
        if (config.Get("summary_rope") > 0) {
            summary_rope_gain = weights.Take("summary.rope.gain");
            weights.Find("summary.rope.gain.shift");
            weights.Find("summary.rope.gain.role");
            const std::int64_t half = width / 2;
            std::vector<float> turns(static_cast<std::size_t>(context * width));
            for (std::int64_t offset = 0; offset < context; ++offset) {
                for (std::int64_t pair = 0; pair < half; ++pair) {
                    const double angle = static_cast<double>(offset) * std::pow(10000.0, -static_cast<double>(pair) / static_cast<double>(half));
                    turns[static_cast<std::size_t>(offset * width + pair)] = static_cast<float>(std::cos(angle));
                    turns[static_cast<std::size_t>(offset * width + half + pair)] = static_cast<float>(std::sin(angle));
                }
            }
            summary_turns = Tensor::FromData({context, width}, std::move(turns), device);
        }

        if (config.Get("output_table") > 0) {
            output_pieces = weights.Take("output_pieces");
        }
        if (config.Get("decoder_output_map") > 0) {
            decoder_output_map = weights.Take("decoder_output_map");
        }
        if (config.Get("decoder_identity") > 0) {
            decoder_identity_gain = weights.Take("decoder_input.identity.gain");
            weights.Find("decoder_input.identity.gain.shift");
            weights.Find("decoder_input.identity.gain.role");
        }
        for (std::int64_t pass = 1; config.Get("decoder_loop") > 0 && pass < config.Get("decoder_passes", 1); ++pass) {
            decoder_loop_gate.push_back(weights.Take("decoder.loop" + std::to_string(pass) + ".gate"));
        }
        if (config.Get("mlm_copy") > 0) {
            // Read by pretraining only.
            for (const char *part : {"query", "key", "sink", "gate"}) {
                weights.Find(std::string("mlm_copy.") + part);
            }
        }

        step_positions = weights.Take("step_positions");
        decoder_gain = weights.Take("decoder_gain");
        shifted("decoder_gain", false);
        decoder_up = weights.Take("decoder_up");
        decoder_down = weights.Take("decoder_down");
        state_gain = weights.Take("state_gain");
        logit_bias = weights.Find("logit_bias");
        if (config.Get("anchor_bias") > 0) {
            anchor_bias = weights.Take("anchor.bias");
            anchor_gain = weights.Take("anchor.gain");
        }
        if (config.Get("decoder_attention") > 0) {
            decoder_attention_gain = weights.Take("decoder_attention_gain");
            shifted("decoder_attention_gain", false);
            decoder_query = weights.Take("decoder_query");
            decoder_key = weights.Take("decoder_key");
            decoder_value = weights.Take("decoder_value");
            decoder_output = weights.Take("decoder_output");
            if (config.Get("decoder_null") == 1) {
                null_key = weights.Take("decoder_null_key");
                null_value = weights.Take("decoder_null_value");
            } else if (config.Get("decoder_null") > 1) {
                null_key = Tensor::Zeros({width}, device);
                null_value = Tensor::Zeros({width}, device);
            }
        }
        if (config.Get("copy_path") > 0) {
            copy_query = weights.Take("copy.query");
            copy_key = weights.Take("copy.key");
            copy_key_bias = weights.Take("copy.key_bias");
        }
        for (std::int64_t at = 0; at < config.Get("decoder_in"); ++at) {
            const std::string name = "decoder_in" + std::to_string(at);
            decoder_entry.push_back({weights.Take(name + ".norm"), weights.Take(name + ".up"), weights.Take(name + ".down")});
        }
        if (config.Get("decoder_input_norm") > 0) {
            for (const char *part : {"variable", "piece", "position"}) {
                const std::string name = std::string("decoder_input.") + part + ".gain";
                decoder_part_gain.push_back(weights.Take(name));
                weights.Find(name + ".shift");
                weights.Find(name + ".role");
            }
            decoder_size_gain = weights.Take("decoder_input.size.gain");
            weights.Find("decoder_input.size.gain.shift");
            weights.Find("decoder_input.size.gain.role");
        }
        for (std::int64_t back = 0; back < config.Get("decoder_conv"); ++back) {
            decoder_conv.push_back(weights.Take("decoder_conv." + std::to_string(back)));
        }
        // Negative: the norm after the convolution without the convolution.
        if (config.Get("decoder_conv") != 0) {
            decoder_conv_gain = weights.Take("decoder_conv.gain");
            weights.Find("decoder_conv.gain.shift");
            weights.Find("decoder_conv.gain.role");
        }
        decoder_mix_up = weights.Find("decoder_mix.up");
        decoder_mix_down = weights.Find("decoder_mix.down");
        const auto blocks = [&](const std::string &prefix, std::int64_t many, std::vector<DecoderBlock> &into) {
            for (std::int64_t at = 0; at < many; ++at) {
                const std::string name = prefix + std::to_string(at) + ".";
                const auto take = [&](const char *part) { return weights.Take(name + part); };
                into.push_back(
                    {take("query_norm"), take("key_norm"), take("query"), take("key"), take("value"), take("output"), take("mlp_norm"), take("up"),
                     take("down")}
                );
            }
        };
        blocks("decoder_self", config.Get("decoder_self"), looped_blocks);
        blocks("decoder_out", config.Get("decoder_out"), out_blocks);
        if (looped_blocks.empty()) {
            throw std::runtime_error("checkpoint needs unsupported architecture: no decoder_self blocks");
        }

        std::vector<float> mask(static_cast<std::size_t>(vocabulary), 0.0f);
        for (const std::int64_t special : {kPiecePad, kPieceBos, kPieceUnk, kPieceMask}) {
            mask[static_cast<std::size_t>(special)] = kMasked;
        }
        vocab_mask = Tensor::FromData({1, vocabulary}, std::move(mask), device);
        std::vector<float> same_head(static_cast<std::size_t>(width * width), 0.0f), identity(same_head.size(), 0.0f);
        for (std::int64_t row = 0; row < width; ++row) {
            identity[static_cast<std::size_t>(row * width + row)] = legacy ? 1.0f : 0.0f;
            for (std::int64_t column = row / head * head; column < (row / head + 1) * head; ++column) {
                same_head[static_cast<std::size_t>(row * width + column)] = 1.0f;
            }
        }
        head_blocks = Tensor::FromData({width, width}, std::move(same_head), device);
        eye = Tensor::FromData({width, width}, std::move(identity), device);
        stacked_blocks = Tensor::Concat({head_blocks, head_blocks}, 0);
        if (config.Get("window_rope") > 0) {
            const std::int64_t half = head / 2;
            std::vector<float> cosines(static_cast<std::size_t>(context * half)), sines(cosines.size());
            for (std::int64_t position = 0; position < context; ++position) {
                for (std::int64_t pair = 0; pair < half; ++pair) {
                    const double angle = static_cast<double>(position) * std::pow(10000.0, -static_cast<double>(pair) / static_cast<double>(half));
                    cosines[static_cast<std::size_t>(position * half + pair)] = static_cast<float>(std::cos(angle));
                    sines[static_cast<std::size_t>(position * half + pair)] = static_cast<float>(std::sin(angle));
                }
            }
            rope_cos = Tensor::FromData({1, context, 1, half}, std::move(cosines), device);
            rope_sin = Tensor::FromData({1, context, 1, half}, std::move(sines), device);
        }
        if (roled) {
            for (const std::string &piece : vocab.pieces) {
                const unsigned char start = piece.empty() ? 0 : static_cast<unsigned char>(piece[0]);
                piece_roles.push_back(
                    piece.empty()                                          ? 0
                    : piece.starts_with(kContinuation)                     ? 5
                    : IsScriptKeyword(piece)                               ? 1
                    : std::isdigit(start)                                  ? 4
                    : std::isalpha(start) || start == '_' || start >= 0x80 ? 3
                                                                           : 2
                );
            }
        }
        if (const std::vector<std::string> unread = weights.Unread(); !unread.empty()) {
            throw std::runtime_error("checkpoint holds " + std::to_string(unread.size()) + " tensors this engine does not read, first " + unread.front());
        }
        parameters = weights.Parameters();
    }

    Model Model::Load(const std::string &path, Ct::Device device) {
        std::string metadata;
        auto stored = Ct::serialize::ReadAll(path, &metadata);
        const nlohmann::json header = nlohmann::json::parse(metadata);
        if (header.value("format", 0) != 2 || !header.value("subwords", false)) {
            throw std::runtime_error("unsupported checkpoint: format 2 with a subword vocabulary is required");
        }
        auto state = std::make_unique<State>();
        state->device = device;
        state->config = ReadConfig(header.at("config"));

        const bool percent = header.value("text_encoding", std::string()) == "percent";
        const auto strings = [&](const char *key) {
            std::vector<std::string> out = header.value(key, std::vector<std::string>{});
            if (percent) {
                std::ranges::transform(out, out.begin(), PercentDecode);
            }
            return out;
        };
        Vocab &vocab = state->vocab;
        vocab.pieces = strings("pieces");
        for (std::size_t at = kPieceSpecials; at < vocab.pieces.size(); ++at) {
            vocab.index.emplace(vocab.pieces[at], static_cast<std::int64_t>(at));
        }
        const std::vector<std::string> features = strings("features");
        for (std::size_t at = 0; at < features.size(); ++at) {
            vocab.feature_index.emplace(features[at], static_cast<std::int64_t>(at));
        }
        for (std::string &name : strings("engram_names")) {
            vocab.engram_names.insert(std::move(name));
        }

        const Config &config = state->config;
        state->width = config.Get("width");
        state->heads = config.Get("heads");
        state->block = config.Get("block");
        state->context = config.Get("context");
        state->vocabulary = static_cast<std::int64_t>(vocab.pieces.size());
        // Sizes that are divided by, indexed with or allocated from before any tensor could disprove them.
        const std::int64_t passes = config.Get("loop_passes", 1), first = config.Get("loop_first"), last = config.Get("loop_last");
        if (state->width < 2 || state->width > (1 << 12) || state->heads < 1 || state->width % state->heads != 0 || (state->width / state->heads) % 2 != 0 ||
            state->width / state->heads > 128 || state->block < 1 || state->context < 1 || state->context > (1 << 20) || state->vocabulary < kPieceSpecials ||
            config.Get("layers") < 1 || config.Get("identities") < 0 || config.Get("max_parts") < 0 || passes < 1 || passes > 64 ||
            (passes > 1 && (first < 0 || first > last || last >= config.Get("layers")))) {
            throw std::runtime_error("checkpoint has impossible dimensions");
        }
        state->head = state->width / state->heads;

        Weights weights(std::move(stored), device, config.Get("qat_bits"), config.Get("qat_group"));
        state->Build(weights);
        return Model(std::move(state));
    }

    Model::Model(std::unique_ptr<State> state) : state_(std::move(state)) {}
    Model::Model(Model &&) noexcept = default;
    Model::~Model() = default;
    const Config &Model::Settings() const { return state_->config; }
    const Vocab &Model::Vocabulary() const { return state_->vocab; }
    std::int64_t Model::Parameters() const { return state_->parameters; }

    Groups Model::State::Group(const std::vector<std::vector<std::int64_t>> &lists, const std::vector<std::int64_t> &fallback, std::int64_t rows) const {
        std::map<std::int64_t, std::vector<std::size_t>> by_width;
        for (std::size_t list = 0; list < lists.size(); ++list) {
            by_width[static_cast<std::int64_t>(std::bit_ceil(std::max<std::size_t>(lists[list].size(), 1)))].push_back(list);
        }
        const auto placed = [&](const std::vector<std::int64_t> &ids, std::int64_t height) {
            Ct::RowIndex index = Ct::RowIndex::Prepare(ids, height);
            index.Upload(device);
            return index;
        };
        Groups groups;
        std::vector<std::int64_t> order(lists.size(), 0);
        std::int64_t row = 0;
        for (const auto &[span, members] : by_width) {
            const auto many = static_cast<std::int64_t>(members.size());
            std::vector<std::int64_t> ids(static_cast<std::size_t>(many * span)), owners;
            std::vector<float> weights(ids.size(), 0.0f), masked(ids.size(), kMasked);
            for (std::size_t at = 0; at < members.size(); ++at) {
                const std::vector<std::int64_t> &list = lists[members[at]];
                for (std::size_t slot = 0; slot < static_cast<std::size_t>(span); ++slot) {
                    const std::size_t to = at * static_cast<std::size_t>(span) + slot;
                    ids[to] = slot < list.size() ? list[slot] : list.empty() ? fallback[members[at]] : list[0];
                    if (slot < list.size()) {
                        weights[to] = 1.0f / static_cast<float>(list.size());
                        masked[to] = 0.0f;
                    }
                }
                order[members[at]] = row + static_cast<std::int64_t>(at);
                owners.push_back(static_cast<std::int64_t>(members[at]));
            }
            groups.index.push_back(placed(ids, rows));
            groups.members.push_back(placed(owners, static_cast<std::int64_t>(lists.size())));
            groups.weights.push_back(Tensor::FromData({many, span, 1}, std::move(weights), device));
            groups.mask.push_back(Tensor::FromData({many, span}, std::move(masked), device));
            row += many;
        }
        groups.order = placed(order, std::max<std::int64_t>(row, 1));
        std::vector<float> present(lists.size());
        for (std::size_t list = 0; list < lists.size(); ++list) {
            present[list] = lists[list].empty() ? 0.0f : 1.0f;
        }
        groups.present = Tensor::FromData({static_cast<std::int64_t>(lists.size()), 1}, std::move(present), device);
        return groups;
    }

    // The windows of one pass, each padded to the same whole number of attention windows.
    Batch Model::State::Prepare(std::span<const Sample> samples) const {
        Batch batch;
        std::size_t longest = 1;
        for (const Sample &sample : samples) {
            longest = std::max(longest, sample.pieces.size());
            batch.locals += static_cast<std::int64_t>(sample.variables.size());
        }
        const auto windows = static_cast<std::int64_t>(samples.size());
        const std::int64_t per = std::min(context, (static_cast<std::int64_t>(longest) + block - 1) / block * block), tokens = per * windows;
        const auto span = static_cast<std::size_t>(per), size = static_cast<std::size_t>(tokens);
        batch.windows = windows;
        batch.per = per;
        batch.tokens = tokens;

        const auto rows = [&](const std::vector<std::int64_t> &ids, std::int64_t many) {
            Ct::RowIndex index = Ct::RowIndex::Prepare(ids, many);
            index.Upload(device);
            return index;
        };

        std::vector<std::int64_t> piece(size, kPiecePad), kind(size, 0), identity(size, 0), role(size, 0), token_local(size, 0), use_offset(size, 0),
            angle(size, 0);
        std::vector<float> token_weight(size, 0.0f), key_keep(size, 0.0f);
        std::vector<std::vector<std::int64_t>> occurrences(static_cast<std::size_t>(batch.locals)), features;
        const std::int64_t identities_limit = config.Get("identities");
        std::int64_t first_local = 0;
        for (std::size_t window = 0; window < samples.size(); ++window) {
            const Sample &sample = samples[window];
            for (std::size_t at = 0; at < std::min(sample.pieces.size(), span); ++at) {
                const std::size_t token = window * span + at;
                piece[token] = sample.pieces[at];
                kind[token] = sample.kinds[at];
                key_keep[token] = 1.0f;
                const std::int32_t local = sample.locals[at];
                if (!piece_roles.empty()) {
                    role[token] = sample.kinds[at] == 3   ? 7
                                  : local >= 0            ? 8
                                  : sample.kinds[at] == 2 ? 6
                                  : sample.kinds[at] == 1 ? 5
                                                          : piece_roles[static_cast<std::size_t>(piece[token])];
                }
                if (local >= 0) {
                    // Locals past the table share the "no identity" row rather than alias another local.
                    identity[token] = local < identities_limit ? 1 + local : 0;
                    std::vector<std::int64_t> &uses = occurrences[static_cast<std::size_t>(first_local + local)];
                    uses.push_back(static_cast<std::int64_t>(token));
                    use_offset[token] = static_cast<std::int64_t>(token) - uses.front();
                    token_local[token] = first_local + local;
                    token_weight[token] = 1.0f;
                }
            }
            first_local += static_cast<std::int64_t>(sample.variables.size());
            batch.local_window.insert(batch.local_window.end(), sample.variables.size(), static_cast<std::int64_t>(window));
        }
        batch.pieces = rows(piece, vocabulary);
        batch.kinds = rows(kind, kinds.Size(0));
        batch.identities = rows(identity, identities_limit + 1);
        if (!piece_roles.empty()) {
            batch.roles = rows(role, kScriptRoles);
        }
        batch.local_identity.assign(static_cast<std::size_t>(batch.locals), 0);
        for (std::size_t at = 0; at < size; ++at) {
            if (token_weight[at] > 0.0f) {
                batch.local_identity[static_cast<std::size_t>(token_local[at])] = identity[at];
            }
        }
        // window_locals: window attention reads and writes only within a block of some local's use.
        std::vector<float> near(size, config.Get("window_locals") > 0 ? 0.0f : 1.0f);
        for (std::int64_t key = 0; config.Get("window_locals") > 0 && key < tokens; ++key) {
            if (token_weight[static_cast<std::size_t>(key)] > 0.0f) {
                const std::int64_t first = key / per * per;
                for (std::int64_t at = std::max(first, key - block); at < std::min(first + per, key + block + 1); ++at) {
                    near[static_cast<std::size_t>(at)] = 1.0f;
                }
            }
        }
        if (config.Get("window_locals") > 0) {
            batch.near = Tensor::FromData({tokens, 1}, std::vector<float>(near), device);
        }
        // function_read: each block reads the function opened latest among its tokens, as a whole.
        if (config.Get("function_read") > 0 && per % block == 0) {
            std::vector<std::map<std::int32_t, std::pair<std::int64_t, std::int64_t>>> spans(samples.size()); // function -> first, last token
            std::size_t most = 0;
            for (std::size_t window = 0; window < samples.size(); ++window) {
                const std::vector<std::int32_t> &functions = samples[window].functions;
                for (std::int64_t at = 0; at < static_cast<std::int64_t>(functions.size()) && at < per; ++at) {
                    if (const std::int32_t function = functions[static_cast<std::size_t>(at)]; function > 0) {
                        spans[window].try_emplace(function, at, at).first->second.second = at;
                    }
                }
                most = std::max(most, spans[window].size());
            }
            if (most > 0) {
                const std::int64_t chunks = per / block, many = static_cast<std::int64_t>(most);
                std::vector<float> member(static_cast<std::size_t>(windows * many * chunks), 0.0f), reader(member.size(), 0.0f), inside(size, 0.0f);
                for (std::size_t window = 0; window < samples.size(); ++window) {
                    const std::vector<std::int32_t> &functions = samples[window].functions;
                    const std::size_t base = window * static_cast<std::size_t>(many * chunks);
                    std::map<std::int32_t, std::int64_t> order;
                    for (const auto &[function, range] : spans[window]) {
                        const auto index = static_cast<std::int64_t>(order.size());
                        order[function] = index;
                        for (std::int64_t chunk = range.first / block; chunk <= range.second / block; ++chunk) {
                            member[base + static_cast<std::size_t>(index * chunks + chunk)] = 1.0f;
                        }
                    }
                    for (std::int64_t chunk = 0; chunk < chunks; ++chunk) {
                        std::int32_t read = 0;
                        std::int64_t opened = -1;
                        for (std::int64_t at = chunk * block; at < (chunk + 1) * block; ++at) {
                            const std::int32_t function = static_cast<std::size_t>(at) < functions.size() ? functions[static_cast<std::size_t>(at)] : 0;
                            if (function > 0 && spans[window].at(function).first > opened) {
                                opened = spans[window].at(function).first;
                                read = function;
                            }
                        }
                        if (read <= 0) {
                            continue;
                        }
                        reader[base + static_cast<std::size_t>(chunk * many + order.at(read))] = 1.0f;
                        for (std::int64_t at = chunk * block; at < (chunk + 1) * block && static_cast<std::size_t>(at) < functions.size(); ++at) {
                            inside[window * span + static_cast<std::size_t>(at)] = functions[static_cast<std::size_t>(at)] == read ? 1.0f : 0.0f;
                        }
                    }
                }
                batch.function_member = Tensor::FromData({windows, many, chunks}, std::move(member), device);
                batch.function_reader = Tensor::FromData({windows, chunks, many}, std::move(reader), device);
                batch.in_function = Tensor::FromData({tokens, 1}, std::move(inside), device);
            }
        }
        batch.token_locals = rows(token_local, std::max<std::int64_t>(batch.locals, 1));
        batch.token_weights = Tensor::FromData({tokens, 1, 1}, std::move(token_weight), device);

        if (structure_table.Defined()) {
            const std::int64_t fine = config.Get("structure_codes") > 1;
            const std::int64_t fields = fine ? kStructureFields : kStructureBaseFields;
            const std::int64_t buckets = fine ? kStructureFineBuckets : kStructureBuckets;
            // Summed rows are scaled so a wider table neither outweighs the other inputs nor collects a larger gradient.
            const float scale = fine ? 1.0f / std::sqrt(static_cast<float>(kStructureFields)) : 1.0f;
            const std::int64_t pairs = config.Get("structure_pairs") > 0 ? kStructurePairs : 0, entries = kStructureFields + pairs;
            std::vector<std::int64_t> ids(size * static_cast<std::size_t>(entries), 0);
            std::vector<float> weights(ids.size(), 0.0f);
            for (std::size_t token = 0; token < size; ++token) {
                const Sample &sample = samples[token / span];
                const std::size_t source = token % span * kStructureFields, first = token * static_cast<std::size_t>(entries);
                for (std::int64_t field = 0; field < fields; ++field) {
                    const std::size_t at = source + static_cast<std::size_t>(field), to = first + static_cast<std::size_t>(field);
                    ids[to] = field * buckets;
                    weights[to] = scale;
                    if (at < sample.structure.size()) {
                        if (sample.structure[at] != kStructureAbsent) {
                            ids[to] = field * buckets + sample.structure[at];
                        } else if (field == 4) {
                            ids[to] = fields * buckets; // the one field whose absence has a row of its own
                        } else {
                            weights[to] = 0.0f;
                        }
                    }
                }
                if (pairs == 0 || source + kStructureFields > sample.structure.size()) {
                    continue;
                }
                std::int64_t base = 0;
                for (std::size_t pair = 0; pair < kStructurePairKeys.size(); ++pair) {
                    const StructurePair &key = kStructurePairKeys[pair];
                    const std::uint8_t one = sample.structure[source + key.first], two = sample.structure[source + key.second];
                    if (one != kStructureAbsent && two != kStructureAbsent && !(key.local && one == 0)) {
                        const std::size_t to = first + kStructureFields + pair;
                        const std::int64_t row = base + std::min<std::int64_t>(one, key.firsts - 1) * key.seconds + std::min<std::int64_t>(two, key.seconds - 1);
                        ids[to] = UnreachableStructureRows().at(static_cast<std::size_t>(row));
                        weights[to] = scale;
                    }
                    base += key.firsts * key.seconds;
                }
            }
            batch.structure = rows(ids, structure_table.Size(0));
            batch.structure_weights = Tensor::FromData({tokens, entries, 1}, std::move(weights), device);
        }
        if (flow_table.Defined()) {
            std::vector<std::int64_t> ids(size * kFlowFields, 0);
            std::vector<float> weights(ids.size(), 0.0f);
            for (std::size_t window = 0; window < samples.size(); ++window) {
                const std::vector<std::uint8_t> &flow = samples[window].flow;
                for (std::size_t at = 0; at < flow.size() && at < span * kFlowFields; ++at) {
                    ids[window * span * kFlowFields + at] = static_cast<std::int64_t>(at % kFlowFields) * kFlowBuckets + flow[at];
                    weights[window * span * kFlowFields + at] = 1.0f / std::sqrt(static_cast<float>(kFlowFields));
                }
            }
            batch.flow = rows(ids, kFlowFields * kFlowBuckets);
            batch.flow_weights = Tensor::FromData({tokens, kFlowFields, 1}, std::move(weights), device);
        }
        if (std::ranges::any_of(layers, [](const Layer &layer) { return layer.scope_mix.Defined(); })) {
            // Row 0 is the identity rotation, for padding and for windows without scope ids.
            std::vector<float> table(static_cast<std::size_t>(head), 0.0f);
            std::fill(table.begin(), table.begin() + head / 2, 1.0f);
            for (std::size_t window = 0; window < samples.size(); ++window) {
                const Sample &sample = samples[window];
                if (!sample.scope_angles || sample.scope_angles->empty()) {
                    continue;
                }
                const auto functions = static_cast<std::int64_t>(sample.scope_angles->size()) / head;
                const auto offset = static_cast<std::int64_t>(table.size()) / head;
                table.insert(table.end(), sample.scope_angles->begin(), sample.scope_angles->end());
                for (std::size_t at = 0; at < sample.scopes.size() && at < span; ++at) {
                    angle[window * span + at] = sample.scopes[at] < functions ? offset + sample.scopes[at] : 0;
                }
            }
            const auto many = static_cast<std::int64_t>(table.size()) / head;
            batch.scope_rows = rows(angle, many);
            batch.scope_table = Tensor::FromData({many, head}, std::move(table), device);
        }
        if (engram_table.Defined()) {
            const std::int64_t buckets = config.Get("engram_buckets");
            std::vector<std::int64_t> ids(size * kEngramReads, 0);
            for (std::size_t window = 0; window < samples.size(); ++window) {
                const Sample &sample = samples[window];
                const auto length = static_cast<std::int64_t>(std::min(sample.pieces.size(), span));
                const bool keyed = sample.engram_keys && !sample.engram_keys->empty();
                const auto symbols = keyed ? static_cast<std::int64_t>(sample.engram_keys->size()) : 0;
                // Each token hashes the two and three symbols on either side of it; past either end reads as all ones.
                for (std::int64_t at = 0; at < length; ++at) {
                    std::size_t read = (window * span + static_cast<std::size_t>(at)) * kEngramReads;
                    const std::int64_t own = keyed ? sample.engram_symbol[static_cast<std::size_t>(at)] : at;
                    for (const std::int64_t side : {-1, 1}) {
                        std::uint64_t hash = side < 0 ? 0x9e3779b97f4a7c15ull : 0xc2b2ae3d27d4eb4full;
                        for (std::int64_t order = 1; order <= 3; ++order) {
                            const std::int64_t other = (keyed ? own : at) + side * order;
                            const std::uint64_t seen =
                                keyed ? (other >= 0 && other < symbols ? (*sample.engram_keys)[static_cast<std::size_t>(other)] : ~0ull)
                                      : (other >= 0 && other < length ? static_cast<std::uint64_t>(sample.pieces[static_cast<std::size_t>(other)]) : ~0ull);
                            hash = (hash ^ seen) * 0x100000001b3ull;
                            hash ^= hash >> 29;
                            if (order >= 2) {
                                ids[read++] = static_cast<std::int64_t>((hash * 0xbf58476d1ce4e5b9ull >> 17) % static_cast<std::uint64_t>(buckets));
                            }
                        }
                    }
                }
            }
            batch.engram = rows(ids, buckets);
            const float read = config.Get("engram_scaled") > 0 ? 1.0f / std::sqrt(static_cast<float>(kEngramReads)) : 1.0f;
            batch.engram_weights = Tensor::FromData({tokens, kEngramReads, 1}, std::vector<float>(ids.size(), read), device);
        }

        const std::vector<std::int64_t> fallback(occurrences.size(), 0);
        batch.occurrences = Group(occurrences, fallback, tokens);
        if (!summary_use.empty() && !occurrences.empty()) {
            std::vector<std::int64_t> first;
            for (const std::vector<std::int64_t> &uses : occurrences) {
                first.push_back(uses.empty() ? 0 : uses.front());
            }
            batch.first_uses = rows(first, tokens);
        }
        if (summary_background_gain.Defined() && !occurrences.empty()) {
            std::vector<std::vector<std::int64_t>> documents;
            std::vector<std::int64_t> starts;
            for (std::size_t window = 0; window < samples.size(); ++window) {
                std::vector<std::int64_t> &document = documents.emplace_back(std::min(samples[window].pieces.size(), span));
                starts.push_back(static_cast<std::int64_t>(window * span));
                std::iota(document.begin(), document.end(), starts.back());
            }
            batch.background = Group(documents, starts, tokens);
            batch.background_rows = rows(batch.local_window, windows);
        }
        if (summary_rope_gain.Defined()) {
            batch.use_offsets = rows(use_offset, context);
        }
        for (const Sample &sample : samples) {
            for (const Local &local : sample.variables) {
                features.push_back(local.features);
                batch.anchors.push_back(&local.anchors);
            }
        }
        if (feature_table.Defined()) {
            batch.features = Group(features, std::vector<std::int64_t>(features.size(), 0), feature_table.Size(0));
        }
        // Which tokens show each piece, so a name can be copied from where the script spells it.
        for (std::size_t window = 0; copy_key.Defined() && window < samples.size(); ++window) {
            const Sample &sample = samples[window];
            std::map<std::int64_t, std::vector<std::int64_t>> shown;
            for (std::size_t at = 0; at < std::min(sample.pieces.size(), span); ++at) {
                const std::int64_t value = sample.pieces[at];
                if (value >= kPieceSpecials && sample.kinds[at] <= 2) {
                    shown[value].push_back(static_cast<std::int64_t>(window * span + at));
                }
            }
            std::vector<std::vector<std::int64_t>> lists;
            std::vector<std::int64_t> first, map(static_cast<std::size_t>(vocabulary), static_cast<std::int64_t>(shown.size()));
            for (auto &[value, uses] : shown) {
                map[static_cast<std::size_t>(value)] = static_cast<std::int64_t>(lists.size());
                first.push_back(uses.front());
                lists.push_back(std::move(uses));
            }
            batch.copy_pieces.push_back(lists.empty() ? Groups() : Group(lists, first, tokens));
            batch.copy_map.push_back(rows(map, static_cast<std::int64_t>(shown.size()) + 1));
        }

        std::vector<float> mask;
        for (std::size_t window = 0; window < samples.size(); ++window) {
            for (std::int64_t at = 0; at < heads; ++at) {
                for (std::size_t key = window * span; key < (window + 1) * span; ++key) {
                    mask.push_back(key_keep[key] > 0.0f && near[key] > 0.0f ? 0.0f : kMasked);
                }
            }
        }
        batch.window_mask = Tensor::FromData({windows * heads, per}, std::move(mask), device);
        for (std::size_t window = 0; decoder_query.Defined() && window < samples.size(); ++window) {
            const std::int64_t keys = per + (null_key.Defined() ? 1 : 0);
            std::vector<float> cross;
            for (std::int64_t at = 0; at < heads; ++at) {
                for (std::size_t key = window * span; key < (window + 1) * span; ++key) {
                    cross.push_back(key_keep[key] > 0.0f ? 0.0f : kMasked);
                }
                if (null_key.Defined()) {
                    cross.push_back(0.0f);
                }
            }
            batch.cross_mask.push_back(Tensor::FromData({heads, 1, keys}, std::move(cross), device));
        }
        if (std::ranges::any_of(layers, [](const Layer &layer) { return layer.temperature.Defined(); })) {
            // Sharper on longer scripts, measured against the model's context.
            std::vector<float> grown;
            for (const Sample &sample : samples) {
                grown.push_back(std::log(static_cast<float>(sample.pieces.size()) + 1.0f) / std::log(static_cast<float>(context) + 1.0f));
            }
            batch.grown = Tensor::FromData({windows, 1, 1}, std::move(grown), device);
        }
        batch.key_keep = Tensor::FromData({windows, per, 1}, std::move(key_keep), device);
        return batch;
    }

    // Attention of one query per group over the group's rows.
    static Tensor Pick(const Tensor &source, const Ct::RowIndex &index, const Tensor &mask, const Tensor &queries, float scale) {
        const std::int64_t many = mask.Size(0), span = mask.Size(1), columns = source.Size(1);
        const Tensor rows = source.GatherRows(index).Reshape({many, span, columns});
        const Tensor picked = ((rows * queries).Sum(2) * scale + mask).Softmax(1);
        return (rows * picked.Reshape({many, span, 1})).Sum(1);
    }

    // Mean of each group's rows, or attention over them when a query is given.
    Tensor Model::State::Gather(const Tensor &source, const Groups &groups, std::int64_t columns, const Tensor &query) const {
        std::vector<Tensor> parts;
        for (std::size_t group = 0; group < groups.index.size(); ++group) {
            if (!query.Defined()) {
                parts.push_back(source.GatherWeightedSum(groups.index[group], groups.weights[group]));
                continue;
            }
            // Weights sum to 1 for a non-empty list and 0 for an empty one, which then pools to zero as the mean does.
            parts.push_back(Pick(source, groups.index[group], groups.mask[group], query.Reshape({1, 1, columns}), 1.0f) * groups.weights[group].Sum(1));
        }
        return parts.empty() ? Tensor::Zeros({0, columns}, device) : Tensor::Concat(parts, 0).GatherRows(groups.order);
    }

    Tensor Model::State::GatherBy(const Tensor &source, const Groups &groups, std::int64_t columns, const Tensor &queries) const {
        const float scale = 1.0f / std::sqrt(static_cast<float>(columns));
        std::vector<Tensor> parts;
        for (std::size_t group = 0; group < groups.index.size(); ++group) {
            const Tensor mine = queries.GatherRows(groups.members[group]);
            parts.push_back(Pick(source, groups.index[group], groups.mask[group], mine.Reshape({mine.Size(0), 1, columns}), scale));
        }
        return Tensor::Concat(parts, 0).GatherRows(groups.order) * groups.present;
    }

    // RmsNorm with the gain's learned shift, and its per-role shift when `batch` gives the tokens' roles.
    Tensor Model::State::NormShift(const Tensor &value, const Tensor &gain, const std::string &name, const Batch *batch, const Tensor &post) const {
        const auto shift = shifts.find(name);
        const auto role = role_shifts.find(name);
        const bool roled = batch != nullptr && role != role_shifts.end() && value.Numel() == batch->tokens * width;
        return value.RmsNormShift(
            gain, 1e-5f, shift == shifts.end() ? Tensor() : shift->second, roled ? role->second : Tensor(), roled ? &batch->roles : nullptr, post
        );
    }

    // Per head, a rotation between identity and each token's scope angle, composed with its rope angle.
    Tensor Model::State::ScopeTurn(const Layer &layer, const Batch &batch) const {
        const std::int64_t planes = head / 2, functions = batch.scope_table.Size(0);
        const Tensor mix = layer.scope_mix.Clamp(-1.0f, 1.0f).Reshape({1, heads, planes});
        const Tensor cosine = (batch.scope_table.Narrow(1, 0, planes).Reshape({functions, 1, planes}) - 1.0f) * mix + 1.0f;
        const Tensor sine = batch.scope_table.Narrow(1, planes, planes).Reshape({functions, 1, planes}) * mix;
        const Tensor inverse = (cosine * cosine + sine * sine + 1e-6f).Pow(-0.5f);
        return Rope(
            Tensor::Concat({cosine * inverse, sine * inverse}, 2)
                .Reshape({functions, width})
                .GatherRows(batch.scope_rows)
                .Reshape({batch.windows, batch.per, heads, head})
        );
    }

    Tensor Model::State::CrossRead(const Loop &loop, const std::string &gate) const {
        // BlendSum scales each part by 1 + weight, so the stored gate is offset to read as itself.
        return Tensor::BlendSum(loop.writes, (gates.at(gate) + -1.0f).Reshape({static_cast<std::int64_t>(loop.writes.size()), width}));
    }

    // Local layers attend within a sliding window; global layers read the whole script through linear attention.
    Tensor Model::State::Attention(const Layer &layer, const Batch &batch, const Tensor &normed) const {
        const std::int64_t tokens = batch.tokens, windows = batch.windows, per = batch.per;
        const std::vector<Tensor> projected = normed.LinearShared({layer.query, layer.key, layer.value});
        if (!layer.global) {
            const auto split = [&](const Tensor &rows) { return rows.Reshape({windows, per, heads, head}); };
            Tensor query = split(projected[0]), key = split(projected[1]);
            if (layer.scope_mix.Defined()) {
                const Tensor turn = ScopeTurn(layer, batch);
                query = query.RotatePairs(turn);
                key = key.RotatePairs(turn);
            } else {
                query = Rope(query);
                key = Rope(key);
            }
            const Tensor read = query.WindowAttention(key, split(projected[2]), batch.window_mask, block, 1.0f / std::sqrt(static_cast<float>(head)))
                                    .Reshape({tokens, width});
            return batch.near.Defined() ? read * batch.near : read;
        }
        const auto whole = [&](const Tensor &rows) { return rows.Reshape({windows, per, width}); };
        const auto feature = [&](const Tensor &rows) {
            if (!layer.feature_map.Defined()) {
                return whole(rows).Sigmoid();
            }
            Tensor logits = rows.Linear(layer.feature_map * head_blocks + eye, Tensor());
            if (layer.temperature.Defined()) {
                logits = whole(logits * (layer.temperature * kGainScale).Exp().Reshape({1, width})) * batch.grown;
            }
            return logits.Reshape({windows, per, heads, head}).Softmax(3).Reshape({windows, per, width});
        };
        const Tensor query = feature(projected[0]);
        const Tensor key = feature(projected[1]) * batch.key_keep;
        // The numerator may read rotated copies of q and k beside the plain ones; the denominator never rotates.
        Tensor query_rows = query, key_rows = key, blocks = head_blocks;
        const bool scoped = layer.scope_mix.Defined(), positional = layer.rope_mix.Defined();
        if (scoped || positional) {
            const std::int64_t planes = head / 2;
            Tensor cosine, sine;
            if (!positional) {
                const Tensor angles = batch.scope_table.GatherRows(batch.scope_rows);
                cosine = angles.Narrow(1, 0, planes).Reshape({windows, per, 1, planes});
                sine = angles.Narrow(1, planes, planes).Reshape({windows, per, 1, planes});
            }
            const auto rotate = [&](const Tensor &rows) {
                const Tensor split = rows.Reshape({windows, per, heads, head});
                if (positional) {
                    return whole(Rope(split));
                }
                const Tensor first = split.Narrow(3, 0, planes), second = split.Narrow(3, planes, planes);
                return whole(Tensor::Concat({first * cosine - second * sine, second * cosine + first * sine}, 3));
            };
            const Tensor mix = (positional ? layer.rope_mix : layer.scope_mix).Reshape({heads, planes});
            const Tensor per_dim = Tensor::Concat({mix, mix}, 1).Reshape({width});
            query_rows = Tensor::Concat({query - query * per_dim, rotate(query) * per_dim}, 2);
            key_rows = Tensor::Concat({key, rotate(key)}, 2);
            blocks = stacked_blocks;
        }
        const Tensor state = key_rows.TransposedMatMul(whole(projected[2])) * blocks;
        const Tensor denominator = (query * key.Sum(1, true)).MatMul(head_blocks) + 1e-6f;
        Tensor attended = (query_rows.MatMul(state) / denominator).Reshape({tokens, width});
        if (!layer.function_gain.Defined() || !batch.function_member.Defined()) {
            return attended;
        }
        // The same attention again over the enclosing function only. A block's summary is one [keys, head] matrix per
        // head, so the sums over blocks carry no cross-head zeros.
        const std::int64_t chunks = tokens / block;
        const auto by_head = [&](const Tensor &rows) {
            const std::int64_t copies = rows.Numel() / (tokens * width);
            return rows.Reshape({tokens, copies, heads, head})
                .Transpose(1, 2)
                .Reshape({chunks, block, heads, copies * head})
                .Transpose(1, 2)
                .Reshape({chunks * heads, block, copies * head});
        };
        const std::int64_t features = key_rows.Numel() / tokens;
        const Tensor chunk_state = by_head(key_rows).TransposedMatMul(by_head(whole(projected[2]))).Reshape({chunks, features * head});
        const Tensor chunk_sums = key.Reshape({chunks, block, width}).Sum(1);
        const Tensor own_state = OverGroup(batch.function_member, batch.function_reader, chunk_state).Reshape({chunks * heads, features / heads, head});
        const Tensor own_sums = OverGroup(batch.function_member, batch.function_reader, chunk_sums).Reshape({chunks, 1, width});
        const Tensor own_denominator = (query.Reshape({chunks, block, width}) * own_sums).MatMul(head_blocks) + 1e-6f;
        const Tensor read = by_head(query_rows).MatMul(own_state).Reshape({chunks, heads, block, head}).Transpose(1, 2).Reshape({chunks, block, width});
        const Tensor own = (read / own_denominator).Reshape({tokens, width});
        const Tensor added = config.Get("function_read") > 1 ? own : own - attended;
        return attended + added * batch.in_function * layer.function_gain.Reshape({1, width});
    }

    // Adds every sub-block of `layer` into the stream `x`; `tracked` also collects what each kind wrote.
    void Model::State::Run(const Layer &layer, const Batch &batch, Tensor &x, std::vector<Tensor> *tracked, const Loop *loop) const {
        const auto site = [&](Tensor normed, const std::string &name) {
            if (loop == nullptr) {
                return normed;
            }
            const std::string key = Join(layer.name, name) + ".gate";
            const auto shift = gates.find("loop.pass" + std::to_string(loop->pass) + "." + key);
            if (shift == gates.end()) {
                return normed;
            }
            return normed + shift->second.Reshape({1, width}) + CrossRead(*loop, "loop.read." + key);
        };
        const auto write = [&](Kind kind, Tensor out) {
            if (kind == kTap && layer.tap_mix.Defined()) {
                out = out + (out.RmsNorm(layer.writes[kind], 1e-5f, 0.0f) - out) * layer.tap_mix.Reshape({1, width});
            } else if (layer.writes[kind].Defined()) {
                out = out.RmsNorm(layer.writes[kind], 1e-5f, 0.0f);
            }
            if (tracked != nullptr) {
                Tensor &sum = (*tracked)[kind];
                sum = sum.Defined() ? out + sum : out;
            }
            x = out + x;
        };
        const auto gained = [&](const Tensor &gain, const std::string &name) { return NormShift(x, gain, Join(layer.name, name), &batch); };
        // A convolution reads the normed stream with padding zeroed.
        const auto padded = [&](const Tensor &gain, const std::string &name, const std::string &read) {
            const Tensor rows =
                loop == nullptr
                    ? NormShift(x, gain, Join(layer.name, name), &batch, batch.key_keep.Reshape({batch.tokens})).Reshape({batch.windows, batch.per, width})
                    : site(gained(gain, name), read).Reshape({batch.windows, batch.per, width}) * batch.key_keep;
            return rows;
        };

        if (layer.tap_pool.Defined() && batch.locals > 0) {
            const Tensor pooled = Gather(site(gained(layer.tap_gain, "tap_gain"), "tap"), batch.occurrences, width, Tensor());
            Tensor tap = pooled.Linear(layer.tap_pool, Tensor());
            if (layer.feature_select.Defined() && !batch.features.index.empty()) {
                const std::int64_t columns = config.Get("feature_width");
                const Tensor chosen = GatherBy(feature_table, batch.features, columns, pooled.Linear(layer.feature_select, Tensor()));
                tap = chosen.Linear(layer.tap_feature, Tensor(), tap);
            }
            write(kTap, tap.GatherWeightedSum(batch.token_locals, batch.token_weights).Reshape({batch.tokens, width}));
        }
        if (layer.conv.Defined()) {
            write(kConv, padded(layer.conv_gain, "conv_gain", "conv").SequenceConv(layer.conv).Reshape({batch.tokens, width}));
        }
        if (layer.query.Defined()) {
            const Tensor attended = Attention(layer, batch, site(gained(layer.attention_gain, "attention_gain"), "attention"));
            write(kAttention, attended.Linear(layer.output, Tensor()));
        }
        write(kMlp, site(gained(layer.mlp_gain, "mlp_gain"), "mlp").SwiGLUMlp(layer.up, layer.down, Tensor()));
        for (std::size_t at = 0; at < layer.stacks.size(); ++at) {
            const Stack &stack = layer.stacks[at];
            const std::string name = "stack" + std::to_string(at);
            const Tensor mixed = padded(stack.gain, name + ".gain", name).SequenceConv(stack.conv).Silu().Reshape({batch.tokens, width});
            write(kStack, mixed.Linear(stack.mix, Tensor()));
        }
    }

    // Each token's input: the sum of what is known about it, then the mixing the checkpoint asks for.
    Tensor Model::State::Embed(const Batch &batch) const {
        const std::int64_t tokens = batch.tokens, windows = batch.windows, per = batch.per;
        Tensor x = pieces.GatherRows(batch.pieces) + kinds.GatherRows(batch.kinds) + identities.GatherRows(batch.identities);
        if (roles.Defined()) {
            x = x + roles.GatherRows(batch.roles);
        }
        if (flow_table.Defined()) {
            x = x + flow_table.GatherWeightedSum(batch.flow, batch.flow_weights).Reshape({tokens, width});
        }
        if (structure_table.Defined()) {
            x = x + structure_table.GatherWeightedSum(batch.structure, batch.structure_weights).Reshape({tokens, width});
        }
        if (engram_table.Defined()) {
            const Tensor read = engram_table.GatherWeightedSum(batch.engram, batch.engram_weights).Reshape({tokens, config.Get("engram_width")});
            x = read.Linear(engram_up, Tensor(), x);
        }
        if (positions.Defined()) {
            x = (x.Reshape({windows, per, width}) + (per == context ? positions : positions.Narrow(0, 0, per)).Reshape({1, per, width}))
                    .Reshape({tokens, width});
        }
        const auto unit = [&](const Tensor &rows) {
            return rows.RmsNorm(Tensor::FromData({width}, std::vector<float>(static_cast<std::size_t>(width), 1.0f), device), 1e-5f);
        };
        if (input_center.Defined()) {
            x = unit(x) - input_center;
        }
        if (!neighbour_mix.empty()) {
            const Tensor start = unit(x);
            const Tensor rows = start.Reshape({windows, per, width}) * batch.key_keep;
            x = start;
            for (std::size_t tap = 0; tap < neighbour_mix.size(); ++tap) {
                x = x + rows.SequenceConv(neighbour_shift[tap]).Reshape({tokens, width}).Linear(neighbour_mix[tap], Tensor());
            }
            if (neighbour_center.Defined()) {
                const Tensor written = (x - start).Reshape({windows, per, width});
                const Tensor mean = written * 0.0f + (written * batch.key_keep).Sum(1, true) / (batch.key_keep.Sum(1, true) + 1e-6f);
                x = x - mean.Reshape({tokens, width}) * neighbour_center.Reshape({1, width});
            }
        }
        if (input_mix_up.Defined()) {
            const Tensor start = unit(x);
            x = start.SwiGLUMlp(input_mix_up, input_mix_down, start);
        }
        return input_gain.Defined() ? x.RmsNorm(input_gain, 1e-5f, 1.0f) : x;
    }

    // The trunk: layers loop_first..loop_last run loop_passes times, each later pass reading the one before.
    Tensor Model::State::Encode(const Batch &batch) const {
        const std::int64_t passes = config.Get("loop_passes", 1);
        const auto first = static_cast<std::size_t>(config.Get("loop_first")), last = static_cast<std::size_t>(config.Get("loop_last"));
        const bool crossed = config.Get("loop_cross") > 0, fed = config.Get("loop_inputs") > 0;
        Tensor x = Embed(batch), entry, additions;
        std::vector<Tensor> tracked(kKinds);
        Loop loop;
        std::int64_t pass = 0;
        for (std::size_t at = 0; at < layers.size(); ++at) {
            const bool inside = passes > 1 && at >= first && at <= last;
            if (inside && at == first && pass == 0) {
                entry = x;
            }
            const bool repeating = inside && pass > 0;
            const bool track = inside && (crossed || fed) && pass + 1 < passes;
            if (repeating && crossed) {
                const Tensor read = CrossRead(loop, "loop.cross" + std::to_string(at) + ".gate");
                x = x + read;
                if (track) {
                    additions = additions.Defined() ? additions + read : read;
                }
            }
            Run(layers[at], batch, x, track ? &tracked : nullptr, repeating && fed ? &loop : nullptr);
            if (passes > 1 && at == last && pass + 1 < passes) {
                ++pass;
                const Tensor message = x * gates.at("loop" + std::to_string(pass) + ".gate").Reshape({1, width});
                loop.pass = pass;
                loop.writes.clear();
                for (const Kind kind : loop_kinds) {
                    const Tensor &written = kind == kIn ? additions : tracked[kind];
                    loop.writes.push_back(written.Defined() ? written : Tensor::Zeros({batch.tokens, width}, device));
                }
                tracked.assign(kKinds, Tensor());
                x = entry + message;
                additions = message;
                at = first - 1;
            }
        }
        const Tensor final = NormShift(x, final_gain, "final_gain", &batch);
        return final_scale.Defined() ? final * final.MatMul(final_scale.Reshape({width, 1})).Clamp(-3.0f, 3.0f).Exp() : final;
    }

    // One state per local, pooled over its uses and refined by the reads the checkpoint has.
    Tensor Model::State::Summarize(const Tensor &stream, const Batch &batch) const {
        if (batch.locals <= 0) {
            return Gather(stream, batch.occurrences, width, Tensor());
        }
        // summary_rope scores on keys turned by each use's offset and reads plain values, side by side.
        Tensor table;
        if (summary_rope_gain.Defined()) {
            const Tensor turned = stream.RotatePairs(summary_turns.GatherRows(batch.use_offsets));
            table = Tensor::Concat({stream + (turned - stream) * summary_rope_gain, stream}, 1);
        }
        const auto pooled = [&](const Tensor &query) {
            if (!table.Defined() || !query.Defined()) {
                return Gather(stream, batch.occurrences, width, query);
            }
            const Tensor both = Tensor::Concat({query, Tensor::Zeros({width}, device)}, 0);
            return Gather(table, batch.occurrences, 2 * width, both).Narrow(1, width, width);
        };
        const Tensor unit = Tensor::Zeros({width}, device);
        Tensor states = pooled(pool_query);
        for (std::size_t read = 0; read < summary_use.size(); ++read) {
            const Tensor seen = read == 0 ? stream.GatherRows(batch.first_uses) * batch.occurrences.present : pooled(summary_query[read - 1]);
            states = seen.RmsNorm(unit, 1e-5f, 1.0f).Linear(summary_use[read], Tensor(), states);
        }
        if (summary_again_use.Defined()) {
            const Tensor asked = states.RmsNorm(unit, 1e-5f, 1.0f).Linear(summary_again_query, Tensor());
            Tensor seen;
            if (table.Defined()) {
                // GatherBy scales by 1 / sqrt(its width), here twice the model's.
                const Tensor both = Tensor::Concat({asked * std::sqrt(2.0f), Tensor::Zeros({batch.locals, width}, device)}, 1);
                seen = GatherBy(table, batch.occurrences, 2 * width, both).Narrow(1, width, width);
            } else {
                seen = GatherBy(stream, batch.occurrences, width, asked);
            }
            states = seen.RmsNorm(unit, 1e-5f, 1.0f).Linear(summary_again_use, Tensor(), states);
        }
        if (summary_mlp_up.Defined()) {
            states = states.RmsNorm(unit, 1e-5f, 1.0f).SwiGLUMlp(summary_mlp_up, summary_mlp_down, states);
        }
        if (summary_background_gain.Defined()) {
            states = states - Gather(stream, batch.background, width, summary_background_query).GatherRows(batch.background_rows) * summary_background_gain;
        }
        return states;
    }

    // Cross-attention keys, values and mask with one batch per window, then per window the per-piece copy keys.
    std::vector<Tensor> Model::State::DecoderMemory(const Tensor &stream, const Batch &batch) const {
        if (!decoder_query.Defined()) {
            return {};
        }
        std::vector<Tensor> keys, values, copies;
        for (std::int64_t window = 0; window < batch.windows; ++window) {
            const auto project = [&](const Tensor &weight, const Tensor &null) {
                Tensor rows = stream.Narrow(0, window * batch.per, batch.per).Linear(weight, Tensor()).Reshape({1, batch.per, heads, head});
                if (null.Defined()) {
                    const Tensor slot = Tensor::Zeros({1, 1, width}, device) + null.Reshape({1, 1, width});
                    rows = Tensor::Concat({rows, slot.Reshape({1, 1, heads, head})}, 1);
                }
                return rows;
            };
            const auto at = static_cast<std::size_t>(window);
            keys.push_back(project(decoder_key, null_key));
            values.push_back(project(decoder_value, null_value));
            if (copy_key.Defined()) {
                const Tensor absent = Tensor::Zeros({1, width}, device);
                const Tensor table = batch.copy_pieces[at].index.empty()
                                         ? absent
                                         : Tensor::Concat({Gather(stream, batch.copy_pieces[at], width, Tensor()).Linear(copy_key, copy_key_bias), absent}, 0);
                copies.push_back(table.GatherRows(batch.copy_map[at])); // [vocabulary, width]
            }
        }
        const auto joined = [](const std::vector<Tensor> &parts) { return parts.size() == 1 ? parts.front() : Tensor::Concat(parts, 0); };
        std::vector<Tensor> memory{joined(keys), joined(values), joined(batch.cross_mask)};
        memory.insert(memory.end(), copies.begin(), copies.end());
        return memory;
    }

    Steps
    Model::State::PrepareSteps(const std::vector<std::int64_t> &local, const std::vector<std::span<const std::int64_t>> &prefixes, const Batch &batch) const {
        const std::int64_t max_parts = config.Get("max_parts");
        Steps steps;
        steps.count = static_cast<std::int64_t>(local.size());
        for (const std::int64_t owner : local) {
            const std::int64_t window = batch.local_window[static_cast<std::size_t>(owner)];
            if (steps.segments.empty() || steps.segments.back().first != window) {
                steps.segments.emplace_back(window, 0);
            }
            ++steps.segments.back().second;
        }
        // A prefix trie per local, so beam siblings share the rows of what they have in common.
        std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> nodes;
        std::vector<std::int64_t> row_local, row_previous, row_position, parent;
        const auto child = [&](std::int64_t from, std::int64_t owner, std::int64_t piece) {
            const auto [found, fresh] = nodes.try_emplace({from < 0 ? -1 - owner : from, piece}, static_cast<std::int64_t>(parent.size()));
            if (fresh) {
                row_local.push_back(owner);
                row_previous.push_back(piece);
                row_position.push_back(from < 0 ? 0 : std::min(row_position[static_cast<std::size_t>(from)] + 1, max_parts));
                parent.push_back(from);
            }
            return found->second;
        };
        std::vector<std::int64_t> keys(local.size() * kDecoderWindow, 0), own(local.size());
        std::vector<float> mask(local.size() * static_cast<std::size_t>(heads * kDecoderWindow), kMasked);
        for (std::size_t at = 0; at < local.size(); ++at) {
            std::int64_t row = child(-1, local[at], kPieceBos);
            for (const std::int64_t piece : prefixes[at]) {
                row = child(row, local[at], piece);
            }
            own[at] = row;
            for (std::int64_t slot = 0; slot < kDecoderWindow && row >= 0; ++slot, row = parent[static_cast<std::size_t>(row)]) {
                keys[at * kDecoderWindow + static_cast<std::size_t>(slot)] = row;
                for (std::int64_t h = 0; h < heads; ++h) {
                    mask[(at * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h)) * kDecoderWindow + static_cast<std::size_t>(slot)] = 0.0f;
                }
            }
        }
        const auto rows = static_cast<std::int64_t>(parent.size());
        const auto index = [&](const std::vector<std::int64_t> &ids, std::int64_t many) {
            Ct::RowIndex out = Ct::RowIndex::Prepare(ids, many);
            out.Upload(device);
            return out;
        };
        steps.self_local = index(row_local, batch.locals);
        steps.self_previous = index(row_previous, vocabulary);
        steps.self_position = index(row_position, max_parts + 1);
        steps.self_keys = index(keys, rows);
        steps.self_row = index(own, rows);
        if (decoder_identity_gain.Defined()) {
            std::vector<std::int64_t> identity;
            for (const std::int64_t owner : row_local) {
                identity.push_back(batch.local_identity[static_cast<std::size_t>(owner)]);
            }
            steps.self_identity = index(identity, identities.Size(0));
        }
        steps.self_mask = Tensor::FromData({steps.count * heads, 1, kDecoderWindow}, std::move(mask), device);
        std::vector<std::int64_t> ancestor(static_cast<std::size_t>(rows));
        std::iota(ancestor.begin(), ancestor.end(), std::int64_t{0});
        std::vector<float> keep(static_cast<std::size_t>(rows), 1.0f);
        for (std::size_t back = 0; back < decoder_conv.size(); ++back) {
            for (std::size_t row = 0; row < ancestor.size(); ++row) {
                const std::int64_t above = parent[static_cast<std::size_t>(ancestor[row])];
                if (above < 0) {
                    keep[row] = 0.0f;
                } else {
                    ancestor[row] = above;
                }
            }
            steps.before.push_back(index(ancestor, rows));
            steps.before_keep.push_back(Tensor::FromData({rows, 1}, std::vector<float>(keep), device));
        }

        std::vector<std::int64_t> kind, gate, step;
        std::vector<float> anchor_row, anchor_col;
        for (std::size_t at = 0; anchor_bias.Defined() && at < local.size(); ++at) {
            const std::span<const std::int64_t> prefix = prefixes[at];
            for (const Anchor &anchor : *batch.anchors[static_cast<std::size_t>(local[at])]) {
                if (anchor.pieces.size() < prefix.size() || !std::equal(prefix.begin(), prefix.end(), anchor.pieces.begin())) {
                    continue;
                }
                const std::int64_t next = prefix.size() < anchor.pieces.size() ? anchor.pieces[prefix.size()] : kPieceEos;
                kind.push_back(anchor.kind * 4 + std::min<std::int64_t>(static_cast<std::int64_t>(prefix.size()), 3));
                gate.push_back(anchor.kind);
                step.push_back(static_cast<std::int64_t>(at));
                anchor_row.push_back(static_cast<float>(at));
                anchor_col.push_back(static_cast<float>(next));
            }
        }
        steps.anchors = static_cast<std::int64_t>(kind.size());
        if (steps.anchors > 0) {
            steps.anchor_kind = index(kind, kAnchorTypes * 4);
            steps.anchor_gate = index(gate, kAnchorTypes);
            steps.anchor_step = index(step, steps.count);
            steps.anchor_rows = Tensor::FromData({steps.anchors}, std::move(anchor_row), device);
            steps.anchor_cols = Tensor::FromData({steps.anchors}, std::move(anchor_col), device);
        }
        return steps;
    }

    // Vocabulary logits of the next piece for every live hypothesis.
    Tensor Model::State::Logits(const Tensor &states, const Steps &steps, const std::vector<Tensor> &memory) const {
        const auto unit = [&](const Tensor &value) { return value.RmsNorm(Tensor::Zeros({width}, device), 1e-5f, 1.0f); };
        std::vector<Tensor> parts{states.GatherRows(steps.self_local), pieces.GatherRows(steps.self_previous), step_positions.GatherRows(steps.self_position)};
        for (std::size_t at = 0; at < decoder_part_gain.size(); ++at) {
            parts[at] = parts[at].RmsNorm(decoder_part_gain[at], 1e-5f, 1.0f) * (legacy ? kLegacyPartRms : kDecoderPartRms);
        }
        // `rows` holds every prefix row, which the self-attention blocks read; `input` only each step's own.
        Tensor rows = parts[0] + parts[1] + parts[2];
        if (decoder_identity_gain.Defined()) {
            rows = rows + identities.GatherRows(steps.self_identity).RmsNorm(decoder_identity_gain, 1e-5f, 0.0f) * kDecoderPartRms;
        }
        if (decoder_mix_up.Defined()) {
            rows = unit(rows).SwiGLUMlp(decoder_mix_up, decoder_mix_down, rows);
        }
        if (decoder_conv_gain.Defined()) {
            const Tensor seen = unit(rows);
            for (std::size_t back = 0; back < decoder_conv.size(); ++back) {
                rows = rows + (seen.GatherRows(steps.before[back]) * steps.before_keep[back]).Linear(decoder_conv[back], Tensor());
            }
            rows = rows.RmsNorm(decoder_conv_gain, 1e-5f, 1.0f) * (legacy ? kLegacySumRms : kDecoderSumRms);
        }
        if (legacy && decoder_size_gain.Defined()) {
            rows = rows * (decoder_size_gain * kDecoderSizeStep).Exp();
        }
        Tensor input = rows.GatherRows(steps.self_row);
        for (const DecoderEntry &entry : decoder_entry) {
            input = input.RmsNorm(entry.norm, 1e-5f, 1.0f).SwiGLUMlp(entry.up, entry.down, input);
            rows = rows.RmsNorm(entry.norm, 1e-5f, 1.0f).SwiGLUMlp(entry.up, entry.down, rows);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(head));
        const auto attend = [&](const DecoderBlock &part) {
            const std::vector<Tensor> projected = rows.RmsNorm(part.key_norm, 1e-5f, 1.0f).LinearShared({part.key, part.value});
            const auto keyed = [&](const Tensor &side) { return side.GatherRows(steps.self_keys).Reshape({steps.count, kDecoderWindow, heads, head}); };
            input = input.RmsNorm(part.query_norm, 1e-5f, 1.0f)
                        .Linear(part.query, Tensor())
                        .Reshape({steps.count, 1, heads, head})
                        .MaskedAttention(keyed(projected[0]), keyed(projected[1]), steps.self_mask, scale)
                        .Reshape({steps.count, width})
                        .Linear(part.output, Tensor(), input);
            input = input.RmsNorm(part.mlp_norm, 1e-5f, 1.0f).SwiGLUMlp(part.up, part.down, input);
        };
        const Tensor entry = input; // decoder_loop: every later pass reads it again
        for (std::int64_t pass = 0; pass < config.Get("decoder_passes", 1); ++pass) {
            if (pass > 0 && !decoder_loop_gate.empty()) {
                input = input + entry * decoder_loop_gate[static_cast<std::size_t>(pass - 1)].Reshape({1, width});
            }
            if (!memory.empty()) {
                const Tensor asked = NormShift(input, decoder_attention_gain, "decoder_attention_gain", nullptr)
                                         .Linear(decoder_query, Tensor())
                                         .Reshape({1, steps.count, heads, head});
                input = asked.RunAttention(memory[0], memory[1], memory[2], steps.segments, scale)
                            .Reshape({steps.count, width})
                            .Linear(decoder_output, Tensor(), input);
            }
            std::ranges::for_each(looped_blocks, attend);
        }
        std::ranges::for_each(out_blocks, attend);
        const Tensor state = NormShift(input, decoder_gain, "decoder_gain", nullptr).SwiGLUMlp(decoder_up, decoder_down, input);
        const Tensor normed = state.RmsNorm(state_gain, 1e-5f, 1.0f);
        Tensor logits = (decoder_output_map.Defined() ? normed.MatMul(decoder_output_map) : normed)
                            .MatMulTransposed(output_pieces.Defined() ? output_pieces : pieces);
        if (memory.size() > 3) {
            const Tensor asked = normed.Linear(copy_query, Tensor());
            std::vector<Tensor> copied;
            std::int64_t first = 0;
            for (const auto &[window, count] : steps.segments) {
                copied.push_back(asked.Narrow(0, first, count).MatMulTransposed(memory[3 + static_cast<std::size_t>(window)]));
                first += count;
            }
            logits = logits + Tensor::Concat(copied, 0);
        }
        if (steps.anchors > 0) {
            const Tensor values = anchor_bias.GatherRows(steps.anchor_kind).Reshape({steps.anchors}) +
                                  (normed.GatherRows(steps.anchor_step) * anchor_gain.GatherRows(steps.anchor_gate)).Sum(1);
            logits = logits.AddAt(steps.anchor_rows, steps.anchor_cols, values);
        }
        return logit_bias.Defined() ? logits + logit_bias : logits;
    }

    std::size_t Model::WindowsPerPass() const { return state_->device == Ct::Device::Cpu ? 1 : 16; }

    std::vector<std::vector<Guess>> Model::Generate(std::span<const Sample> samples, std::int64_t beam) const {
        struct Hypothesis {
            std::int64_t local = 0;
            std::vector<std::int64_t> rows;
            double score = 0.0;
        };
        beam = std::max<std::int64_t>(beam, 1);
        const State &state = *state_;
        const Batch batch = state.Prepare(samples);
        const Tensor stream = state.Encode(batch);
        const Tensor states = state.Summarize(stream, batch);
        const std::vector<Tensor> memory = state.DecoderMemory(stream, batch);
        const auto locals = static_cast<std::size_t>(batch.locals);
        std::vector<std::vector<Guess>> finished(locals);
        std::vector<Hypothesis> live;
        std::int64_t next_local = 0;
        for (const Sample &sample : samples) {
            for (const Local &local : sample.variables) {
                if (local.target) {
                    live.push_back({next_local, {}, 0.0});
                }
                ++next_local;
            }
        }
        const std::int64_t columns = state.vocabulary;
        constexpr std::size_t kChunk = 4096;
        const auto keep = static_cast<std::size_t>(std::min(beam + 1, columns));
        for (std::int64_t position = 0; position <= kRunawaySteps && !live.empty(); ++position) {
            std::vector<std::vector<Hypothesis>> expanded(locals);
            for (std::size_t first = 0; first < live.size(); first += kChunk) {
                const std::size_t last = std::min(live.size(), first + kChunk);
                std::vector<std::int64_t> local;
                std::vector<std::span<const std::int64_t>> prefixes;
                for (std::size_t at = first; at < last; ++at) {
                    local.push_back(live[at].local);
                    prefixes.emplace_back(live[at].rows);
                }
                const Tensor probabilities = (state.Logits(states, state.PrepareSteps(local, prefixes, batch), memory) + state.vocab_mask).Softmax(1);
                const Tensor best = probabilities.TopK(static_cast<std::int64_t>(keep));
                const std::vector<float> &values = best.Data();
                for (std::size_t at = first; at < last; ++at) {
                    const Hypothesis &hypothesis = live[at];
                    const float *line = values.data() + (at - first) * 2 * keep;
                    for (std::size_t rank = 0; rank < keep; ++rank) {
                        const auto column = static_cast<std::int64_t>(line[keep + rank]);
                        const double score = hypothesis.score + std::log(std::max(static_cast<double>(line[rank]), 1e-30));
                        if (column == kPieceEos) {
                            if (!hypothesis.rows.empty()) {
                                finished[static_cast<std::size_t>(hypothesis.local)].push_back({state.vocab.Decode(hypothesis.rows), score});
                            }
                            continue;
                        }
                        const bool continues = state.vocab.pieces[static_cast<std::size_t>(column)].starts_with(kContinuation);
                        // A repeated whole word is almost always a loop (`pivot_pivot`); letters may repeat.
                        if (position == kRunawaySteps || (continues && hypothesis.rows.empty()) ||
                            (!continues && std::ranges::find(hypothesis.rows, column) != hypothesis.rows.end())) {
                            continue;
                        }
                        Hypothesis next = hypothesis;
                        next.rows.push_back(column);
                        next.score = score;
                        expanded[static_cast<std::size_t>(hypothesis.local)].push_back(std::move(next));
                    }
                }
            }
            live.clear();
            for (std::size_t local = 0; local < expanded.size(); ++local) {
                std::vector<Hypothesis> &candidates = expanded[local];
                // Scores only fall, so a hypothesis below the beam-th finished name can never enter the kept names.
                if (static_cast<std::int64_t>(finished[local].size()) >= beam) {
                    std::vector<double> scores;
                    for (const Guess &guess : finished[local]) {
                        scores.push_back(guess.score);
                    }
                    std::nth_element(scores.begin(), scores.begin() + (beam - 1), scores.end(), std::greater<>());
                    const double floor = scores[static_cast<std::size_t>(beam - 1)];
                    std::erase_if(candidates, [&](const Hypothesis &hypothesis) { return hypothesis.score < floor; });
                }
                std::ranges::sort(candidates, [](const Hypothesis &left, const Hypothesis &right) { return left.score > right.score; });
                for (std::size_t at = 0; at < candidates.size() && static_cast<std::int64_t>(at) < beam; ++at) {
                    live.push_back(std::move(candidates[at]));
                }
            }
        }
        for (std::vector<Guess> &guesses : finished) {
            std::ranges::sort(guesses, [](const Guess &left, const Guess &right) { return left.score > right.score; });
            if (static_cast<std::int64_t>(guesses.size()) > beam) {
                guesses.resize(static_cast<std::size_t>(beam));
            }
        }
        return finished;
    }
} // namespace Fae
