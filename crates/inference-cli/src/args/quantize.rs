//! Quantize command argument structs for UQFF generation

use super::model::parse_positive_usize;
use super::{parse_arch, parse_dtype};
use clap::{Args, Subcommand, ValueEnum};
use inference_api::engine::{
    AutoDeviceMapParams, DEFAULT_CALIBRATION_CHUNK, IsqOrganization, ModelDType, NormalLoaderType,
    PagedCacheLayers, PagedCacheType,
};
use std::path::PathBuf;

use super::{FormatOptions, ModelFormat};

/// What `quantize` writes: a UQFF of a model, or an `asr` GGUF of a speech recogniser
#[derive(Subcommand, Clone)]
pub enum QuantizeCommand {
    #[command(flatten)]
    Uqff(Box<QuantizeModelType>),

    /// Speech recogniser `.nemo` to an `asr` GGUF (Parakeet, hybrid and streaming FastConformers)
    Asr(AsrQuantizeOptions),

    /// HiDream-O1-Image (or -Dev) checkpoint to a GGUF, its text stack quantized
    #[command(name = "hidream-o1")]
    HiDreamO1(HiDreamQuantizeOptions),

    /// The world-generation checkpoints laid out for distribution, WorldStereo-2 and umT5 as GGUFs
    Worldgen(WorldgenQuantizeOptions),

    /// A float GGUF to a quantized GGUF: per-tensor types by name pattern, weighed by an imatrix
    Gguf(GgufQuantizeOptions),

    /// A `.cimatrix` collected online as llama.cpp's imatrix (`.dat`) under a GGUF's tensor names
    Imatrix(ImatrixConvertOptions),

    /// Nemotron 3.5 Transcribe's audio GGUF (its `--mmproj`) from NVIDIA's checkpoint directory
    #[command(name = "nemotron-transcribe-audio")]
    NemotronTranscribeAudio(NemotronTranscribeAudioOptions),

    /// A multimodal checkpoint's towers (vision, audio) as one llama.cpp-style mmproj GGUF
    Mmproj(MmprojOptions),

    /// A text model to EXL3 (exllamav3's layout) from a calibration file, a layer at a time: each layer encoded
    /// against the inputs the layers before it, already encoded, give it
    Exl3(Exl3QuantizeOptions),

    /// Each linear's input Hessian (`X^T X / n`) of a text model over a calibration file, for `quantize gguf --hessians`
    /// (and exllamav3's converter): a layer at a time through the device, the model on the host
    Hessians(HessiansOptions),

    /// A model's KL divergence from llama-perplexity bases (`--kl-divergence-base`) over each base's own chunks, a
    /// layer at a time through the device with the model on the host: models too large for the GPU score in minutes
    Kld(Box<KldOptions>),

    /// Which layers' K/V cache a low bit width hurts, scored as decoding reads the cache over llama-perplexity bases:
    /// each layer in turn at `--probe`, the model loaded once. Prints the model's KV cache profile
    KvLayers(KvLayersOptions),

    /// Which type each group of a model's tensors takes, chosen by what it costs the model's KL divergence: groups found
    /// in the GGUF, a sweep of their types, the best choice for a size, and a refinement measured in place
    #[command(subcommand)]
    Recipe(RecipeCommand),
}

#[derive(Args, Clone)]
pub struct HessiansOptions {
    /// Hugging Face model ID, local model directory or full-precision GGUF file (BF16/F16/F32)
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// Calibration text, varied (several domains): GPTQ fit to one domain loses on others
    #[arg(long)]
    pub calibration_file: PathBuf,

    /// Output directory (one `<linear>.safetensors` each, holding `hin`)
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// For a GGUF, the original model whose `config.json` and tokenizer a multimodal GGUF needs
    #[arg(long)]
    pub tok_model_id: Option<String>,

    /// Tokens the model reads at once, besides the BOS
    #[arg(long, default_value_t = DEFAULT_CALIBRATION_CHUNK, value_parser = parse_positive_usize)]
    pub chunk_size: usize,

    /// Give a MoE layer's experts each their own Hessian for the gate and up projections, from the tokens routed to
    /// them, instead of the shared expert's for all
    #[arg(long)]
    pub per_expert: bool,

    /// A quantized GGUF of the model run beside it, routed as the model: writes GPTAQ's statistics, each dense linear's
    /// Hessian over the quantized model's inputs and their cross moment with the drift from the model's (`-m` a GGUF,
    /// streamed). For measuring a finished file; to make one with GPTAQ, use `quantize gguf --calibration-file`
    #[arg(long, conflicts_with = "resident")]
    pub twin: Option<PathBuf>,

    /// Route the twin's experts by its own router instead of the model's routes
    #[arg(long, requires = "twin")]
    pub twin_free_routes: bool,

    /// Load the model whole onto its device and collect over it, instead of a layer at a time (which a model that
    /// cannot stream falls back to)
    #[arg(long)]
    pub resident: bool,

    /// The device to run on (`cuda:N`, `vulkan:N`, `cpu`, ...) [default: the best available]
    #[arg(long)]
    pub device: Option<String>,
}

#[derive(Args, Clone)]
pub struct KldOptions {
    /// Hugging Face model ID, local model directory or GGUF file (a split one's shards `;`-separated)
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// For a GGUF, the original model whose `config.json` and tokenizer a multimodal GGUF needs
    #[arg(long)]
    pub tok_model_id: Option<String>,

    /// The llama-perplexity KL divergence base to score against, or with `--text` the base to write. Repeatable: all
    /// are scored in one pass over the model
    #[arg(long, required = true)]
    pub kld_base: Vec<PathBuf>,

    /// An overlay GGUF (`quantize gguf --only`) scored as the model with its tensors in place of the model's, beside
    /// the model itself. Repeatable
    #[arg(long, conflicts_with = "text")]
    pub candidate: Vec<PathBuf>,

    /// Write the scores to this file as JSON: `[{name, scores: [{kld_base, kld, chunk_klds, ...}]}]`, the model first,
    /// then each candidate, each with a score a base
    #[arg(long, conflicts_with = "text")]
    pub scores_out: Option<PathBuf>,

    /// Write `--kld-base` from this model over this text (special tokens parsed, as a chat template writes them),
    /// in llama-perplexity's format, instead of scoring against it
    #[arg(long)]
    pub text: Option<PathBuf>,

    /// With `--text`, the tokens a chunk (each chunk's second half is recorded)
    #[arg(long, default_value_t = 512, requires = "text")]
    pub ctx: usize,

    /// With `--text`, the most chunks written (fewer when the text runs out)
    #[arg(long, default_value_t = 40, requires = "text")]
    pub chunks: usize,

    /// Load the model whole onto its device and score through it, instead of a layer at a time (which a model that
    /// cannot stream falls back to)
    #[arg(long)]
    pub resident: bool,

    /// With `--resident`, score through a paged KV cache of this storage (`q8`, `f8e4m3`, ...), sized for one chunk,
    /// to measure what the cache's quantization costs
    #[arg(long = "pa-cache-type", requires = "resident", value_parser = |s: &str| s.parse::<PagedCacheType>())]
    pub cache_type: Option<PagedCacheType>,

    /// With `--pa-cache-type`, layers stored otherwise: `0=q8,20-27=q6`, or `uniform` for no profile or default rule
    #[arg(long = "pa-cache-layers", requires = "cache_type", value_parser = |s: &str| s.parse::<PagedCacheLayers>())]
    pub cache_layers: Option<PagedCacheLayers>,

    /// The device to run on (`cuda:N`, `vulkan:N`, `cpu`, ...) [default: the best available]
    #[arg(long)]
    pub device: Option<String>,

    /// With `--resident`, score the base's rows through decode steps over a paged cache, each token fed one at a time
    /// as generation feeds its sampled ones (teacher forcing), instead of through one prompt pass: what the decode
    /// path's kernels cost
    #[arg(long, requires = "resident", conflicts_with = "text")]
    pub decode: bool,

    /// The activation dtype to score in [default: bf16 streamed; with `--resident` `auto`, the engine's for the device]
    #[arg(long, value_parser = |s: &str| s.parse::<ModelDType>())]
    pub dtype: Option<ModelDType>,

    /// Whether quantized matmuls also read each int8 activation block's residual [default: the
    /// model's choice]
    #[arg(long, value_name = "true|false")]
    pub residual_activations: Option<bool>,
}

#[derive(Subcommand, Clone)]
pub enum RecipeCommand {
    /// Write the groups a model's tensors fall into as a recipe to edit: `{groups: [{name, pattern, ladder, type}],
    /// rules: ["<regex>=<type>"]}`, a ladder the types a group may take, which steps go between by their size
    Groups {
        #[command(flatten)]
        source: RecipeSourceOptions,

        /// The device the model is for (`cuda:N`, `vulkan:N`, `cpu`, ...), whose kernels limit the ladders' types
        /// [default: the best available]
        #[arg(long)]
        device: Option<String>,

        /// Give the ladders every type worth pricing: lower ones and siblings of about the same size, for several times
        /// a sweep's time and disk
        #[arg(long)]
        wide: bool,

        /// The recipe to write (JSON)
        #[arg(short = 'o', long)]
        output: PathBuf,
    },

    /// Price every type of each group's ladder over a recipe, one group moved at a time
    Sweep {
        #[command(flatten)]
        source: RecipeSourceOptions,

        #[command(flatten)]
        scoring: RecipeScoringOptions,

        /// The recipe to price moves from [default: the groups found in the model]
        #[arg(long)]
        recipe: Option<PathBuf>,

        /// The table to write (JSON), for `allocate`
        #[arg(short = 'o', long)]
        output: PathBuf,
    },

    /// Choose types from a sweep: the least KL divergence within a size, or the smallest size within a KL divergence.
    /// The prices are summed, so measure or refine what it chooses
    #[command(group(clap::ArgGroup::new("target").required(true)))]
    Allocate {
        /// The table `sweep` wrote
        #[arg(long)]
        sweep: PathBuf,

        /// The largest file, in bytes
        #[arg(long, group = "target")]
        max_bytes: Option<u64>,

        /// The highest KL divergence
        #[arg(long, group = "target")]
        max_kld: Option<f64>,

        /// The recipe to write (JSON)
        #[arg(short = 'o', long)]
        output: PathBuf,
    },

    /// Quantize by each recipe and score it, beside its change from the first and that change's error
    Measure {
        #[command(flatten)]
        source: RecipeSourceOptions,

        #[command(flatten)]
        scoring: RecipeScoringOptions,

        /// A recipe (JSON). Repeatable
        #[arg(long = "recipe", required = true)]
        recipes: Vec<PathBuf>,

        /// Write the scores to this file as JSON
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },

    /// Move a recipe's groups along their ladders a step at a time, each step scored in the recipe as it stands and
    /// taken when it beats twice the error of its change and the model still fits
    Refine(RefineOptions),
}

#[derive(Args, Clone)]
pub struct RefineOptions {
    #[command(flatten)]
    pub source: RecipeSourceOptions,

    #[command(flatten)]
    pub scoring: RecipeScoringOptions,

    /// The recipe to start from [default: the groups found in the model]
    #[arg(long)]
    pub recipe: Option<PathBuf>,

    /// Go on from the state an earlier run over the same inputs left
    #[arg(long, conflicts_with = "recipe")]
    pub resume: Option<PathBuf>,

    /// Where the state goes after every round (JSON) [default: the resumed file, or `refine.json` in `--work`]
    #[arg(long)]
    pub state: Option<PathBuf>,

    /// The largest file, in bytes
    #[arg(long)]
    pub max_bytes: u64,

    /// The most rounds, each a quantized model and a scoring pass over it with every step
    #[arg(long, default_value_t = 8, value_parser = parse_positive_usize)]
    pub rounds: usize,

    /// Steps up and down scored together when none alone helps
    #[arg(long, default_value_t = 3)]
    pub pairs: usize,

    /// The refined recipe to write (JSON), for `quantize gguf --recipe`
    #[arg(short = 'o', long)]
    pub output: PathBuf,
}

/// What a recipe's models are quantized from.
#[derive(Args, Clone)]
pub struct RecipeSourceOptions {
    /// The source `.gguf` (F32, F16 or BF16 tensors)
    #[arg(short = 'm', long, required_unless_present = "checkpoint")]
    pub model: Option<PathBuf>,

    /// Without `-m`, the checkpoint to convert; with it, the checkpoint whose expert stacks are read in place of the
    /// GGUF's, as in `quantize gguf`
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,

    /// A converted checkpoint's `tokenizer.ggml.pre`, for a tokenizer llama.cpp's pre-tokenizer table does not know
    #[arg(long, requires = "checkpoint", conflicts_with = "model")]
    pub tokenizer_pre: Option<String>,

    /// llama.cpp's imatrix (`.dat` or `.gguf`), for the tensors no Hessian covers
    #[arg(long)]
    pub imatrix: Option<PathBuf>,

    /// Input Hessians (`quantize hessians`): the tensors they cover are quantized with GPTQ's error feedback
    #[arg(long)]
    pub hessians: Option<PathBuf>,

    /// With `--hessians`, the share of each Hessian's mean diagonal added to it before the feedback
    #[arg(long, default_value_t = inference_api::gguf_requantize::DEFAULT_GPTQ_DAMP, requires = "hessians")]
    pub gptq_damp: f64,

    /// Whose quantizer the bytes match
    #[arg(long, value_enum, default_value_t = QuantizerChoice::IkLlama)]
    pub quantizer: QuantizerChoice,

    /// Quantize on the CPU even where a GPU quantizer writes the type
    #[arg(long)]
    pub cpu: bool,
}

/// What recipes are scored against.
#[derive(Args, Clone)]
pub struct RecipeScoringOptions {
    /// A llama-perplexity KL divergence base (`quantize kld --text` writes one). Repeatable: each move is scored on all
    #[arg(long, required = true)]
    pub kld_base: Vec<PathBuf>,

    /// The original model whose `config.json` and tokenizer a multimodal GGUF needs
    #[arg(long)]
    pub tok_model_id: Option<String>,

    /// The device to score on (`cuda:N`, `vulkan:N`, `cpu`, ...) [default: the best available]
    #[arg(long)]
    pub device: Option<String>,

    /// The directory for the quantized model and its moves, on a disk with room for two of the model
    #[arg(long, default_value = "recipe-work")]
    pub work: PathBuf,
}

#[derive(Args, Clone)]
pub struct KvLayersOptions {
    /// Hugging Face model ID, local model directory or GGUF file (a split one's shards `;`-separated)
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// For a GGUF, the original model whose `config.json` and tokenizer a multimodal GGUF needs
    #[arg(long)]
    pub tok_model_id: Option<String>,

    /// The llama-perplexity KL divergence base whose rows are scored (`quantize kld --text` writes one). Repeatable
    #[arg(long, required = true)]
    pub kld_base: Vec<PathBuf>,

    /// What the layers not being probed store
    #[arg(long = "pa-cache-type", default_value = "q8", value_parser = |s: &str| s.parse::<PagedCacheType>())]
    pub cache_type: PagedCacheType,

    /// What the probed layer stores
    #[arg(long, default_value = "q3/q8", value_parser = |s: &str| s.parse::<PagedCacheType>())]
    pub probe: PagedCacheType,

    /// Layers to probe, such as `0-27` or `3,7,11` [default: every layer with a K/V cache]
    #[arg(long, value_parser = parse_layers)]
    pub layers: Option<LayerList>,

    /// The perplexity cost past which the profile keeps a layer at 8 bits, as a share of the unprobed perplexity
    #[arg(long, default_value_t = 0.01)]
    pub threshold: f64,

    /// The profile's name [default: the model ID]
    #[arg(long)]
    pub name: Option<String>,

    /// Write every score and the profile to this file as JSON: `{unprobed, layers: [{layer, cost, run}], profile}`
    #[arg(short = 'o', long = "output")]
    pub output_path: Option<PathBuf>,

    /// The device to run on (`cuda:N`, `vulkan:N`, `cpu`, ...) [default: the best available]
    #[arg(long)]
    pub device: Option<String>,

    /// The activation dtype to score in [default: the engine's for the device]
    #[arg(long, default_value = "auto", value_parser = |s: &str| s.parse::<ModelDType>())]
    pub dtype: ModelDType,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerList(pub Vec<usize>);

fn parse_layers(s: &str) -> Result<LayerList, String> {
    let mut layers = Vec::new();
    for item in s.split(',') {
        let (first, last) = item.split_once('-').unwrap_or((item, item));
        let layer = |n: &str| {
            n.trim()
                .parse::<usize>()
                .map_err(|_| format!("`{item}` is not a layer or a range of them"))
        };
        let (first, last) = (layer(first)?, layer(last)?);
        if first > last {
            return Err(format!("the layer range `{item}` is empty"));
        }
        layers.extend(first..=last);
    }
    Ok(LayerList(layers))
}

#[derive(Args, Clone)]
pub struct Exl3QuantizeOptions {
    /// Hugging Face model ID or local model directory (full precision)
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// Calibration text, a few hundred thousand tokens of the kind the model will see
    #[arg(long)]
    pub calibration_file: PathBuf,

    /// Output directory
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// Bits per weight: 1 to 8, or 1.5, 2.5, 3.5 (mul1 codebook)
    #[arg(long)]
    pub bits: f64,

    /// Bits per weight of the output head [default: 6]
    #[arg(long)]
    pub head_bits: Option<f64>,

    /// Codebook: mul1, mcg or 3inst [default: mul1]
    #[arg(long)]
    pub codebook: Option<String>,

    /// Load the model whole on the GPU and run it whole per layer (the default loads it on the host and streams one
    /// layer at a time through the GPU, so the model may exceed its memory; a model that cannot stream falls back)
    #[arg(long)]
    pub resident: bool,

    /// The GPU to run on (`cuda:N`) [default: the first]
    #[arg(long)]
    pub device: Option<String>,
}

#[derive(Args, Clone)]
pub struct MmprojOptions {
    /// The checkpoint directory (its config and the safetensors shards holding the towers; others may be absent)
    #[arg(short = 'm', long)]
    pub model: PathBuf,

    /// Output `.gguf` path
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// The matrices' type (`bf16`, `f16`, `f32`, `q8_0`, ...); the checkpoint's own float type by default. Norms,
    /// biases, convolutions and embeddings stay f32
    #[arg(long = "matrix-type")]
    pub matrix_type: Option<String>,
}

#[derive(Args, Clone)]
pub struct NemotronTranscribeAudioOptions {
    /// The checkpoint directory (`config.json`, `model.safetensors`)
    #[arg(short = 'm', long)]
    pub model: PathBuf,

    /// Output `.gguf` path
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,
}

#[derive(Args, Clone)]
pub struct ImatrixConvertOptions {
    /// The `.cimatrix` a calibration apply saved
    #[arg(long)]
    pub cimatrix: PathBuf,

    /// The GGUF whose tensor names the imatrix takes
    #[arg(long)]
    pub gguf: PathBuf,

    /// Output `.dat` path
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// The calibration data's name, recorded in the file
    #[arg(long, default_value = "online calibration")]
    pub dataset: String,
}

#[derive(Args, Clone)]
pub struct GgufQuantizeOptions {
    /// The source `.gguf` (F32, F16 or BF16 tensors). Without one, `--checkpoint` names a Hugging Face checkpoint or
    /// Mistral's own NemoChonk, converted as llama.cpp's `convert_hf_to_gguf.py` converts it (a float GGUF without
    /// `--tensor-type`, FP8 weights as floats), or Inkling 2's own, written as recipe C (the head and embedding Q6_K,
    /// the projections Q8_0, the NVFP4 experts as stored, the others' gate/up Q6_K and down Q8_0)
    #[arg(short = 'm', long, required_unless_present = "checkpoint")]
    pub model: Option<PathBuf>,

    /// Output `.gguf` path
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// `<regex>=<type>`, repeatable: the first pattern a tensor's name matches sets its type (`q8_0`, `q6_k`,
    /// `iq4_ks`, ...); tensors none matches are copied as they are
    #[arg(long = "tensor-type", required_unless_present_any = ["checkpoint", "recipe"])]
    pub tensor_types: Vec<String>,

    /// A recipe `quantize recipe` wrote, its rules after the `--tensor-type` ones
    #[arg(long)]
    pub recipe: Option<PathBuf>,

    /// Without `-m`, the checkpoint to convert. With it, the checkpoint the GGUF was made from (Inkling 2's own), read
    /// in place of its expert stacks: NVFP4 ones written as stored, in llama.cpp's NVFP4 blocks with their per-expert
    /// `<weight>.scale`, unless a rule names another type; those and MXFP8 ones quantized by the rules from their
    /// values (the source's own scales for them dropped)
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,

    /// A converted checkpoint's float type for the tensors no rule quantizes (`f32`, `f16`, `bf16`); the checkpoint's
    /// own by default, as llama.cpp's `--outtype auto` picks it
    #[arg(long, value_enum, requires = "checkpoint", conflicts_with = "model")]
    pub outtype: Option<OuttypeChoice>,

    /// A converted checkpoint's `tokenizer.ggml.pre`, for a tokenizer llama.cpp's pre-tokenizer table does not know
    #[arg(long, requires = "checkpoint", conflicts_with = "model")]
    pub tokenizer_pre: Option<String>,

    /// llama.cpp's imatrix (`.dat` or `.gguf`), keyed by the source's tensor names
    #[arg(long)]
    pub imatrix: Option<PathBuf>,

    /// Whose quantizer the bytes match: ik_llama.cpp's (the default) searches scales further for most types, for lower
    /// error at the same size; llama.cpp's writes its bytes exactly
    #[arg(long, value_enum, default_value_t = QuantizerChoice::IkLlama)]
    pub quantizer: QuantizerChoice,

    /// An earlier output from the same source, imatrix and quantizer, repeatable: tensors it holds at their planned
    /// type are copied from it rather than quantized again
    #[arg(long)]
    pub reuse: Vec<PathBuf>,

    /// Writes only the tensors whose names match this regex, as an overlay: listed after a model quantized from the
    /// same source (`--gguf model.gguf overlay.gguf`), its tensors replace the model's
    #[arg(long)]
    pub only: Option<String>,

    /// Quantize on the CPU even where a GPU quantizer writes the type (both write the same bytes, but for the rounding
    /// of GPTQ's feedback under `--hessians`)
    #[arg(long)]
    pub cpu: bool,

    /// Quantize in the order the model runs its linears, each group of them (q/k/v, output, gate/up, down) fit with
    /// GPTAQ to the float model's outputs over this text, on the inputs the groups already quantized give it. Takes a
    /// dense model (`-m`) and types GPTQ covers; tensors outside the layers get no error feedback. `--cpu` runs the model
    /// on the CPU too
    #[arg(
        long,
        group = "statistics",
        requires = "model",
        conflicts_with_all = ["checkpoint", "reuse", "only"]
    )]
    pub calibration_file: Option<PathBuf>,

    /// With `--calibration-file`, the tokens the model reads at once (besides the BOS)
    #[arg(long, default_value_t = DEFAULT_CALIBRATION_CHUNK, value_parser = parse_positive_usize, requires = "calibration_file")]
    pub chunk_size: usize,

    /// Input Hessians: a directory from `quantize hessians`, or a safetensors file of `[cols, cols]` f32 (`X^T X / n`) by
    /// GGUF tensor name. Tensors with one, of the types GPTQ covers, are quantized with its error feedback, on a CUDA
    /// GPU where there is one (far slower on the CPU)
    #[arg(long, group = "statistics")]
    pub hessians: Option<PathBuf>,

    /// With `--hessians`, weigh the quantizer by their diagonals only, without the error feedback
    #[arg(long, requires = "hessians")]
    pub hessian_weights_only: bool,

    /// With `--hessians` or `--calibration-file`, the share of each Hessian's mean diagonal added to it before the
    /// feedback (GPTQ's damping)
    #[arg(long, default_value_t = inference_api::gguf_requantize::DEFAULT_GPTQ_DAMP, requires = "statistics")]
    pub gptq_damp: f64,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum OuttypeChoice {
    F32,
    F16,
    Bf16,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum QuantizerChoice {
    LlamaCpp,
    IkLlama,
}

#[derive(Args, Clone)]
pub struct WorldgenQuantizeOptions {
    /// A models root as `serve --world-models` takes it
    #[arg(short = 'm', long)]
    pub models: PathBuf,

    /// The folder to lay the package out in, as a models root
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// The type WorldStereo-2's main-block matrices and umT5's matrices take
    #[arg(long = "type", default_value = "q8_0")]
    pub matrices: String,
}

#[derive(Args, Clone)]
pub struct HiDreamQuantizeOptions {
    /// A checkpoint directory (`config.json`, `model*.safetensors`) or a Hugging Face repo
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// Hub revision (branch, tag or commit) of a repo `--model-id`
    #[arg(long)]
    pub revision: Option<String>,

    /// Output `.gguf` path; a name containing `-dev` loads as the Dev variant
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// The text stack's matrix type (`q8_0`, `q6_k`, `q5_0`, `q3_k`); norms, biases and the head stay finer
    #[arg(long = "type", default_value = "q8_0")]
    pub matrices: String,

    /// `<name fragment>=<type>`, repeatable: the first fragment a matrix's name contains sets its type
    #[arg(long)]
    pub keep: Vec<String>,
}

#[derive(Args, Clone)]
pub struct AsrQuantizeOptions {
    /// A `.nemo` file, a directory holding one, or a Hugging Face repo whose only checkpoint it is
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// Hub revision (branch, tag or commit) of a repo `--model-id`
    #[arg(long)]
    pub revision: Option<String>,

    /// Output `.gguf` path
    #[arg(short = 'o', long = "output")]
    pub output_path: PathBuf,

    /// A preset (`q8_0-decoder`, `q6_k-mix`) or the type every matrix takes; `q8_0` writes NVIDIA's own file
    #[arg(long, default_value = "q8_0")]
    pub policy: String,

    /// `<name fragment>=<type>`, repeatable: the first fragment a tensor's name contains sets its type
    #[arg(long)]
    pub keep: Vec<String>,
}

/// Quantize model type selection (base models only, no adapter support)
#[derive(Subcommand, Clone)]
pub enum QuantizeModelType {
    /// Auto-detect model type (recommended)
    Auto {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,

        #[command(flatten)]
        multimodal: QuantizeMultimodalOptions,
    },

    /// Text generation model with explicit architecture
    Text {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        /// Model architecture (required for text models)
        #[arg(short = 'a', long, value_parser = parse_arch)]
        arch: Option<NormalLoaderType>,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,
    },

    /// Multimodal model
    Multimodal {
        #[command(flatten)]
        model: QuantizeModelSourceOptions,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,

        #[command(flatten)]
        multimodal: QuantizeMultimodalOptions,
    },

    /// Embedding model
    Embedding {
        #[command(flatten)]
        model: QuantizePlainModelSourceOptions,

        #[command(flatten)]
        quantization: QuantizeQuantizationOptions,

        #[command(flatten)]
        device: QuantizeDeviceOptions,

        #[command(flatten)]
        output: QuantizeOutputOptions,
    },
}

/// Model source options for quantization
#[derive(Args, Clone)]
pub struct QuantizeModelSourceOptions {
    /// Hugging Face model ID or local model directory; optional when `-f` names local files
    #[arg(short = 'm', long)]
    pub model_id: Option<String>,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: ModelDType,

    #[command(flatten)]
    pub format: QuantizeFormatOptions,

    /// Select an input GGUF artifact by bit width or quant name
    #[arg(long, conflicts_with = "quantized_file")]
    pub quant: Option<String>,
}

#[derive(Args, Clone)]
pub struct QuantizePlainModelSourceOptions {
    /// Hugging Face model ID or local model directory
    #[arg(short = 'm', long)]
    pub model_id: String,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: ModelDType,
}

#[derive(Args, Clone, Default)]
pub struct QuantizeFormatOptions {
    /// Input model format: plain (safetensors) or GGUF. Auto-detected from `-f` when omitted.
    #[arg(long, value_enum)]
    pub format: Option<QuantizeModelFormat>,

    /// GGUF filename(s), separated by semicolons for multiple files
    #[arg(short = 'f', long)]
    pub quantized_file: Option<String>,

    /// GGUF projector override; auto-selected when unambiguous (semicolon-separated for multiple)
    #[arg(long)]
    pub mmproj: Option<String>,

    /// Optional model ID overriding configuration, tokenizer, and processor assets for a GGUF model
    #[arg(long)]
    pub tok_model_id: Option<String>,

    #[doc(hidden)]
    #[arg(skip)]
    pub direct_file_only: bool,
}

impl QuantizeFormatOptions {
    fn normalize(&mut self) -> anyhow::Result<()> {
        let mut format = self.to_format_options();
        format.normalize()?;
        self.update_from_format_options(format)
    }

    fn derive_local_model_root(&mut self) -> anyhow::Result<String> {
        let mut format = self.to_format_options();
        let root = format.derive_local_model_root()?;
        self.update_from_format_options(format)?;
        Ok(root)
    }

    pub(crate) fn to_format_options(&self) -> FormatOptions {
        FormatOptions {
            format: self.format.map(Into::into),
            quantized_file: self.quantized_file.clone(),
            mmproj: self.mmproj.clone(),
            tok_model_id: self.tok_model_id.clone(),
            direct_file_only: self.direct_file_only,
            ..FormatOptions::default()
        }
    }

    fn update_from_format_options(&mut self, format: FormatOptions) -> anyhow::Result<()> {
        self.format = match format.format {
            None => None,
            Some(ModelFormat::Plain) => Some(QuantizeModelFormat::Plain),
            Some(ModelFormat::Gguf) => Some(QuantizeModelFormat::Gguf),
            Some(ModelFormat::Ggml) => {
                anyhow::bail!(
                    "GGML inputs cannot be requantized; use a compatible GGUF or safetensors source"
                )
            }
        };
        self.quantized_file = format.quantized_file;
        self.mmproj = format.mmproj;
        self.tok_model_id = format.tok_model_id;
        self.direct_file_only = format.direct_file_only;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum QuantizeModelFormat {
    #[default]
    Plain,
    Gguf,
}

impl From<QuantizeModelFormat> for ModelFormat {
    fn from(format: QuantizeModelFormat) -> Self {
        match format {
            QuantizeModelFormat::Plain => Self::Plain,
            QuantizeModelFormat::Gguf => Self::Gguf,
        }
    }
}

/// Quantization options for UQFF generation (ISQ-related only, no from_uqff)
#[derive(Args, Clone)]
pub struct QuantizeQuantizationOptions {
    /// Output UQFF quantization type(s). Multiple values can be comma-separated or specified
    /// via repeated --isq flags (e.g., "--isq q4k,q8_0" or "--isq q4k --isq q8_0").
    #[arg(long = "isq", required = true, value_delimiter = ',')]
    pub in_situ_quant: Vec<String>,

    /// ISQ organization strategy: default or moqe
    #[arg(long)]
    pub isq_organization: Option<IsqOrganization>,

    /// imatrix file for enhanced quantization
    #[arg(long)]
    pub imatrix: Option<PathBuf>,

    /// Calibration file for imatrix generation
    #[arg(long, conflicts_with = "imatrix")]
    pub calibration_file: Option<PathBuf>,
}

/// Device options for quantization
#[derive(Args, Clone)]
pub struct QuantizeDeviceOptions {
    /// Force CPU-only execution
    #[arg(long)]
    pub cpu: bool,

    /// Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20")
    #[arg(short = 'n', long, value_delimiter = ';')]
    pub device_layers: Option<Vec<String>>,

    /// Topology YAML file for device mapping
    #[arg(long)]
    pub topology: Option<PathBuf>,

    /// Custom Hugging Face cache directory
    #[arg(long)]
    pub hf_cache: Option<PathBuf>,

    /// Max sequence length for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN)]
    pub max_seq_len: usize,

    /// Max batch size for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE)]
    pub max_batch_size: usize,
}

/// Output options for UQFF generation
#[derive(Args, Clone)]
pub struct QuantizeOutputOptions {
    /// Output path: a `.uqff` file path (single ISQ) or a directory (auto-names files per ISQ type).
    /// Examples: `-o model/model-q4k.uqff` or `-o output/`
    #[arg(short = 'o', long = "output", required = true)]
    pub output_path: PathBuf,

    /// Skip README.md model card generation (generated by default in directory mode)
    #[arg(long)]
    pub no_readme: bool,

    /// Base model ID for the generated README (skips interactive prompt)
    #[arg(long)]
    pub uqff_base_model: Option<String>,

    /// HF repo ID for the generated README and upload hint (skips interactive prompt)
    #[arg(long)]
    pub uqff_repo_id: Option<String>,
}

/// Multimodal model options for quantization
#[derive(Args, Clone, Default)]
pub struct QuantizeMultimodalOptions {
    /// Maximum edge length for image resizing (aspect ratio preserved)
    #[arg(long)]
    pub max_edge: Option<u32>,

    /// Maximum number of images per request
    #[arg(long)]
    pub max_num_images: Option<usize>,

    /// Maximum image dimension for device mapping
    #[arg(long)]
    pub max_image_length: Option<usize>,
}

/// Default options for quantize command when no model type subcommand is specified.
/// These mirror the Auto variant's options and are used to construct QuantizeModelType::Auto.
#[derive(clap::Args, Clone)]
pub struct QuantizeDefaultOptions {
    /// Hugging Face model ID or local model directory; optional when `-f` names local files
    #[arg(short = 'm', long)]
    pub model_id: Option<String>,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: ModelDType,

    #[command(flatten)]
    pub format: QuantizeFormatOptions,

    /// Select an input GGUF artifact by bit width or quant name
    #[arg(long, conflicts_with = "quantized_file")]
    pub quant: Option<String>,

    /// Output UQFF quantization type(s). Multiple values can be comma-separated or specified
    /// via repeated --isq flags (e.g., "--isq q4k,q8_0" or "--isq q4k --isq q8_0").
    #[arg(long = "isq", value_delimiter = ',')]
    pub in_situ_quant: Vec<String>,

    /// ISQ organization strategy: default or moqe
    #[arg(long)]
    pub isq_organization: Option<IsqOrganization>,

    /// imatrix file for enhanced quantization
    #[arg(long)]
    pub imatrix: Option<PathBuf>,

    /// Calibration file for imatrix generation
    #[arg(long, conflicts_with = "imatrix")]
    pub calibration_file: Option<PathBuf>,

    /// Force CPU-only execution
    #[arg(long)]
    pub cpu: bool,

    /// Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20")
    #[arg(short = 'n', long, value_delimiter = ';')]
    pub device_layers: Option<Vec<String>>,

    /// Topology YAML file for device mapping
    #[arg(long)]
    pub topology: Option<PathBuf>,

    /// Custom Hugging Face cache directory
    #[arg(long)]
    pub hf_cache: Option<PathBuf>,

    /// Max sequence length for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN)]
    pub max_seq_len: usize,

    /// Max batch size for automatic device mapping
    #[arg(long, default_value_t = AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE)]
    pub max_batch_size: usize,

    /// Output path: a `.uqff` file path (single ISQ) or a directory (auto-names files per ISQ type).
    #[arg(short = 'o', long = "output")]
    pub output_path: Option<PathBuf>,

    /// Skip README.md model card generation (generated by default in directory mode)
    #[arg(long)]
    pub no_readme: bool,

    /// Base model ID for the generated README (skips interactive prompt)
    #[arg(long)]
    pub uqff_base_model: Option<String>,

    /// HF repo ID for the generated README and upload hint (skips interactive prompt)
    #[arg(long)]
    pub uqff_repo_id: Option<String>,

    /// Maximum edge length for image resizing (aspect ratio preserved)
    #[arg(long)]
    pub max_edge: Option<u32>,

    /// Maximum number of images per request
    #[arg(long)]
    pub max_num_images: Option<usize>,

    /// Maximum image dimension for device mapping
    #[arg(long)]
    pub max_image_length: Option<usize>,
}

impl QuantizeDefaultOptions {
    /// Convert default options into a QuantizeModelType::Auto variant.
    /// Returns an error if required fields are missing.
    pub fn into_quantize_model_type(self) -> anyhow::Result<QuantizeModelType> {
        if self.in_situ_quant.is_empty() {
            return Err(anyhow::anyhow!("--isq is required"));
        }
        let output_path = self
            .output_path
            .ok_or_else(|| anyhow::anyhow!("--output (-o) is required"))?;

        let mut model_type = QuantizeModelType::Auto {
            model: QuantizeModelSourceOptions {
                model_id: self.model_id,
                tokenizer: self.tokenizer,
                dtype: self.dtype,
                format: self.format,
                quant: self.quant,
            },
            quantization: QuantizeQuantizationOptions {
                in_situ_quant: self.in_situ_quant,
                isq_organization: self.isq_organization,
                imatrix: self.imatrix,
                calibration_file: self.calibration_file,
            },
            device: QuantizeDeviceOptions {
                cpu: self.cpu,
                device_layers: self.device_layers,
                topology: self.topology,
                hf_cache: self.hf_cache,
                max_seq_len: self.max_seq_len,
                max_batch_size: self.max_batch_size,
            },
            output: QuantizeOutputOptions {
                output_path,
                no_readme: self.no_readme,
                uqff_base_model: self.uqff_base_model,
                uqff_repo_id: self.uqff_repo_id,
            },
            multimodal: QuantizeMultimodalOptions {
                max_edge: self.max_edge,
                max_num_images: self.max_num_images,
                max_image_length: self.max_image_length,
            },
        };
        normalize_quantize_model_type(&mut model_type)?;
        Ok(model_type)
    }
}

/// Get the effective QuantizeModelType, using default options if no subcommand was provided.
/// Returns an error if no subcommand is provided and required fields are missing.
pub fn resolve_quantize_command(
    command: Option<QuantizeCommand>,
    default_options: QuantizeDefaultOptions,
) -> anyhow::Result<QuantizeCommand> {
    let mut model_type = match command {
        Some(QuantizeCommand::Uqff(model_type)) => *model_type,
        Some(
            other @ (QuantizeCommand::Asr(_)
            | QuantizeCommand::HiDreamO1(_)
            | QuantizeCommand::Worldgen(_)
            | QuantizeCommand::Gguf(_)
            | QuantizeCommand::Imatrix(_)
            | QuantizeCommand::NemotronTranscribeAudio(_)
            | QuantizeCommand::Mmproj(_)
            | QuantizeCommand::Exl3(_)
            | QuantizeCommand::Hessians(_)
            | QuantizeCommand::KvLayers(_)
            | QuantizeCommand::Recipe(_)
            | QuantizeCommand::Kld(_)),
        ) => {
            return Ok(other);
        }
        None => {
            return default_options
                .into_quantize_model_type()
                .map(|m| QuantizeCommand::Uqff(Box::new(m)));
        }
    };
    normalize_quantize_model_type(&mut model_type)?;
    Ok(QuantizeCommand::Uqff(Box::new(model_type)))
}

fn normalize_quantize_model_type(model_type: &mut QuantizeModelType) -> anyhow::Result<()> {
    let model = match model_type {
        QuantizeModelType::Auto { model, .. }
        | QuantizeModelType::Text { model, .. }
        | QuantizeModelType::Multimodal { model, .. } => model,
        QuantizeModelType::Embedding { .. } => return Ok(()),
    };

    model.format.normalize()?;
    if model.quant.is_some() && model.format.quantized_file.is_some() {
        anyhow::bail!("`--quant` and `--quantized-file` are mutually exclusive");
    }
    if model.quant.is_some() && matches!(model.format.format, Some(QuantizeModelFormat::Plain)) {
        anyhow::bail!("`--quant` selects an input GGUF artifact and requires GGUF format");
    }
    let model_id = match model.model_id.take() {
        Some(model_id) => model_id,
        None => model.format.derive_local_model_root()?,
    };
    model.model_id = Some(model_id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use clap::{CommandFactory, Parser};

    use super::*;
    use crate::args::{Cli, Command};

    fn resolve(args: &[&str]) -> anyhow::Result<QuantizeModelType> {
        let cli = Cli::try_parse_from(
            ["inference", "quantize"]
                .into_iter()
                .chain(args.iter().copied()),
        )?;
        let Command::Quantize {
            model_type,
            default_quantize,
        } = cli.command
        else {
            unreachable!()
        };
        match resolve_quantize_command(model_type, default_quantize)? {
            QuantizeCommand::Uqff(model_type) => Ok(*model_type),
            QuantizeCommand::Asr(_)
            | QuantizeCommand::HiDreamO1(_)
            | QuantizeCommand::Worldgen(_)
            | QuantizeCommand::Gguf(_)
            | QuantizeCommand::Imatrix(_)
            | QuantizeCommand::NemotronTranscribeAudio(_)
            | QuantizeCommand::Mmproj(_)
            | QuantizeCommand::Exl3(_)
            | QuantizeCommand::Hessians(_)
            | QuantizeCommand::KvLayers(_)
            | QuantizeCommand::Recipe(_)
            | QuantizeCommand::Kld(_) => {
                unreachable!("these tests quantize UQFF")
            }
        }
    }

    #[test]
    fn asr_takes_a_policy_and_repeated_overrides() {
        let cli = Cli::try_parse_from([
            "inference",
            "quantize",
            "asr",
            "-m",
            "org/recogniser",
            "-o",
            "out.gguf",
            "--policy",
            "q6_k-mix",
            "--keep",
            "joint.=f16",
            "--keep",
            "self_attn=q8_0",
        ])
        .unwrap();
        let Command::Quantize {
            model_type,
            default_quantize,
        } = cli.command
        else {
            unreachable!()
        };
        let Ok(QuantizeCommand::Asr(options)) =
            resolve_quantize_command(model_type, default_quantize)
        else {
            panic!("`quantize asr` resolved to a UQFF job")
        };
        assert_eq!(options.model_id, "org/recogniser");
        assert_eq!(options.output_path, PathBuf::from("out.gguf"));
        assert_eq!(options.policy, "q6_k-mix");
        assert_eq!(options.revision, None);
        assert_eq!(options.keep, ["joint.=f16", "self_attn=q8_0"]);
    }

    #[test]
    fn direct_gguf_infers_format_and_local_root() {
        let root = std::env::temp_dir().join(format!("inference-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("model.gguf");
        fs::write(&model_path, []).unwrap();

        let model_type = resolve(&[
            "-f",
            &model_path.to_string_lossy(),
            "--isq",
            "q4k",
            "-o",
            &root.join("model.uqff").to_string_lossy(),
        ])
        .unwrap();
        let QuantizeModelType::Auto {
            model,
            quantization,
            ..
        } = model_type
        else {
            panic!("expected auto quantize model")
        };
        assert_eq!(
            model.model_id.as_deref().map(Path::new),
            Some(root.as_path())
        );
        assert_eq!(model.format.format, Some(QuantizeModelFormat::Gguf));
        assert_eq!(model.format.quantized_file.as_deref(), Some("model.gguf"));
        assert!(model.format.direct_file_only);
        assert_eq!(quantization.in_situ_quant, ["q4k"]);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn source_quant_and_output_isq_remain_distinct() {
        let model_type = resolve(&[
            "-m",
            "org/model-GGUF",
            "--quant",
            "4",
            "--isq",
            "q8_0",
            "-o",
            "model.uqff",
        ])
        .unwrap();
        let QuantizeModelType::Auto {
            model,
            quantization,
            ..
        } = model_type
        else {
            panic!("expected auto quantize model")
        };
        assert_eq!(model.quant.as_deref(), Some("4"));
        assert_eq!(quantization.in_situ_quant, ["q8_0"]);
        assert!(model.format.quantized_file.is_none());
    }

    #[test]
    fn source_quant_rejects_an_exact_file() {
        let error = match resolve(&[
            "-m",
            "org/model-GGUF",
            "-f",
            "model.gguf",
            "--quant",
            "4",
            "--isq",
            "q8_0",
            "-o",
            "model.uqff",
        ]) {
            Ok(_) => panic!("expected source selection conflict"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("cannot be used with"));
    }

    fn measured(args: &[&str]) -> Result<QuantizeCommand, clap::Error> {
        let cli = Cli::try_parse_from(["inference", "quantize"].iter().chain(args))?;
        let Command::Quantize { model_type, .. } = cli.command else {
            unreachable!()
        };
        Ok(model_type.expect("a quantize subcommand"))
    }

    #[test]
    fn a_recipe_takes_a_source_and_a_target() {
        let parses = |args: &[&str]| measured(&[&["recipe"], args].concat()).is_ok();
        let allocate = ["allocate", "--sweep", "s", "-o", "r"];
        assert!(!parses(&allocate));
        assert!(parses(&[&allocate[..], &["--max-kld", "0.1"]].concat()));
        let both = ["--max-kld", "0.1", "--max-bytes", "9"];
        assert!(!parses(&[&allocate[..], &both].concat()));
        let refine = ["refine", "--kld-base", "b", "--max-bytes", "9", "-o", "r"];
        assert!(!parses(&refine));
        assert!(parses(&[&refine[..], &["--checkpoint", "c"]].concat()));
        let resumed = ["-m", "g", "--resume", "s"];
        assert!(parses(&[&refine[..], &resumed].concat()));
        assert!(!parses(
            &[&refine[..], &resumed, &["--recipe", "r"]].concat()
        ));
    }

    #[test]
    fn kv_layers_takes_a_list_of_layers() {
        let args = [
            "kv-layers",
            "-m",
            "org/m",
            "--kld-base",
            "a",
            "--layers",
            "0-2,5",
        ];
        let QuantizeCommand::KvLayers(options) = measured(&args).unwrap() else {
            panic!("a kv-layers command")
        };
        assert_eq!(options.layers, Some(LayerList(vec![0, 1, 2, 5])));
        assert_eq!(options.probe, "q3/q8".parse().unwrap());
        for layers in ["", "3-1", "a"] {
            let args = [
                "kv-layers",
                "-m",
                "org/m",
                "--kld-base",
                "a",
                "--layers",
                layers,
            ];
            assert!(measured(&args).is_err(), "{layers}");
        }
    }

    #[test]
    fn kld_takes_several_bases_and_candidates() {
        let args = [
            "kld",
            "-m",
            "org/m",
            "--kld-base",
            "a",
            "--kld-base",
            "b",
            "--candidate",
            "x.gguf",
            "--candidate",
            "y.gguf",
            "--scores-out",
            "s.json",
            "--device",
            "vulkan:0",
        ];
        let Ok(QuantizeCommand::Kld(options)) = measured(&args) else {
            panic!("a kld command")
        };
        assert_eq!(options.kld_base, [Path::new("a"), Path::new("b")]);
        assert_eq!(
            options.candidate,
            [Path::new("x.gguf"), Path::new("y.gguf")]
        );
        assert_eq!(options.scores_out.as_deref(), Some(Path::new("s.json")));
        assert_eq!(options.device.as_deref(), Some("vulkan:0"));
        assert!(!options.resident);
        assert!(measured(&["kld", "-m", "org/m"]).is_err());
        let decode = ["kld", "-m", "org/m", "--kld-base", "a", "--decode"];
        assert!(measured(&decode).is_err());
        assert!(measured(&[&decode[..], &["--resident"]].concat()).is_ok());
    }

    #[test]
    fn a_hessian_twin_runs_beside_a_streamed_model() {
        let twin = [
            "hessians",
            "-m",
            "org/m",
            "--calibration-file",
            "t.txt",
            "-o",
            "out",
            "--twin",
            "q.gguf",
            "--twin-free-routes",
        ];
        let Ok(QuantizeCommand::Hessians(options)) = measured(&twin) else {
            panic!("a hessians command")
        };
        assert_eq!(options.chunk_size, DEFAULT_CALIBRATION_CHUNK);
        assert!(options.twin_free_routes && !options.resident && !options.per_expert);
        assert!(measured(&[&twin[..], &["--resident"]].concat()).is_err());
        assert!(measured(&[&twin[..7], &["--twin-free-routes"]].concat()).is_err());
    }

    #[test]
    fn a_calibration_text_stands_in_for_the_hessians_of_a_gguf() {
        let model = [
            "gguf",
            "-m",
            "m.gguf",
            "-o",
            "q.gguf",
            "--tensor-type",
            "a=q4_k",
        ];
        let given = |extra: &[&str]| measured(&[&model[..], extra].concat());
        let in_order = ["--calibration-file", "t.txt"];
        for extra in [&["--chunk-size", "512"][..], &["--gptq-damp", "0.01"]] {
            assert!(given(&[&in_order[..], extra].concat()).is_ok());
            assert!(given(extra).is_err());
        }
        assert!(given(&["--hessians", "h", "--gptq-damp", "0.01"]).is_ok());
        for other in [["--hessians", "h"], ["--reuse", "r.gguf"], ["--only", "a"]] {
            assert!(
                given(&[&in_order[..], &other].concat()).is_err(),
                "{other:?}"
            );
        }
    }

    #[test]
    fn help_only_advertises_supported_input_formats() {
        let mut command = Cli::command();
        let quantize = command
            .find_subcommand_mut("quantize")
            .expect("quantize subcommand");
        let help = quantize.render_long_help().to_string();
        let help_lower = help.to_ascii_lowercase();

        assert!(help_lower.contains("possible values: plain, gguf"));
        assert!(!help_lower.contains("ggml"));
        assert!(!help.contains("--gqa"));

        let embedding = quantize
            .find_subcommand_mut("embedding")
            .expect("embedding subcommand");
        let embedding_help = embedding.render_long_help().to_string();
        assert!(!embedding_help.contains("--format"));
        assert!(!embedding_help.contains("--quantized-file"));
        assert!(!embedding_help.contains("--quant"));
    }
}
