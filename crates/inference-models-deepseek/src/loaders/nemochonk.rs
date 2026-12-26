use super::*;
use crate::nemochonk::{
    config::{Block, Config, FfnKind},
    vl::VlModel,
};

const CHAT_TEMPLATE: &str = include_str!("../nemochonk/chat_template.jinja");
const BOS: &str = "<s>";
const EOS: &str = "</s>";
const LAYER: &str = r"^layers\.(\d+)\.";
// a layer of the stack or the MTP head's
const ANY_LAYER: &str = r"^(?:layers\.\d+|mtp_layers\.0)";
const EXPERTS: &str = r"experts\.(?:\d+\.)?(?:w1|w2|up_proj|down_proj)";
const EMBEDDINGS: &str = "tok_embeddings.weight";
const HEAD: &str = "output.weight";
// a feed-forward or an MXFP4 expert with no gate
const UNGATED: usize = 2;
const MXFP4_BLOCK_BYTES: usize = 17;
const MXFP4_BLOCK_VALUES: usize = 32;

/// `NormalLoader` for NemoChonk's text model.
pub struct NemoChonkLoader;
/// `MultimodalLoader` for NemoChonk with its image tower.
pub struct NemoChonkVlLoader;

struct Sizing<'a> {
    cfg: &'a Config,
    dtype: DType,
    pack: PackFactor,
}

impl Sizing<'_> {
    // sizes in bytes; what quantization leaves alone counts in the model's dtype
    fn bytes(&self, quantizable: usize, plain: usize) -> usize {
        (quantizable / self.pack + plain) * self.dtype.size_in_bytes()
    }

    fn mixer(&self, recurrent: bool) -> usize {
        let cfg = self.cfg;
        let h = cfg.dim;
        if recurrent {
            let gdp = cfg.gdp();
            let v = gdp.heads * gdp.v_head_dim;
            let projections = gdp.conv_dim() + gdp.heads * (gdp.householder + 1) + 2 * v;
            self.bytes(
                h * projections,
                gdp.conv_dim() * gdp.conv_kernel + v + 2 * gdp.heads + h,
            )
        } else {
            let heads = cfg.n_heads + cfg.n_kv_heads;
            let indexer = cfg.dsa.head_dim * (cfg.dsa.n_heads + 1) + cfg.dsa.n_heads;
            let projections = 2 * heads * cfg.head_dim + indexer;
            self.bytes(h * projections, 3 * h + 2 * cfg.dsa.head_dim)
        }
    }

    fn moe(&self) -> usize {
        let (h, moe) = (self.cfg.dim, &self.cfg.moe);
        let experts = UNGATED * moe.num_experts * moe.expert_hidden_dim * moe.expert_latent_dim;
        let experts = if self.cfg.converted.mxfp4_experts && self.pack == PackFactor::ONE {
            experts / MXFP4_BLOCK_VALUES * MXFP4_BLOCK_BYTES
        } else {
            self.bytes(experts, 0)
        };
        let beside = UNGATED * h * (moe.expert_latent_dim + moe.shared_hidden_dim());
        let router = moe.num_experts * (h + 1) * DType::F32.size_in_bytes();
        experts + self.bytes(beside, 2 * h + moe.expert_latent_dim) + router
    }

    fn block(&self, block: &Block) -> usize {
        let ffn = match block.ffn {
            Some((_, FfnKind::Dense)) => {
                self.bytes(UNGATED * self.cfg.dim * self.cfg.hidden_dim, self.cfg.dim)
            }
            Some((_, FfnKind::Moe)) => self.moe(),
            None => 0,
        };
        self.mixer(block.recurrent) + ffn
    }

    // the MTP layer with its projection of [embedding; hidden] and three norms
    fn mtp(&self) -> usize {
        let h = self.cfg.dim;
        self.mixer(false) + self.moe() + self.bytes(2 * h * h, 3 * h)
    }
}

// the block each of the checkpoint's layers belongs to
fn block_of_layer(cfg: &Config) -> Result<Vec<usize>> {
    let blocks = cfg.blocks()?;
    let mixers = blocks.iter().map(|block| block.mixer).collect::<Vec<_>>();
    Ok((0..cfg.hybrid_layer_pattern.len())
        .map(|layer| mixers.partition_point(|&mixer| mixer <= layer) - 1)
        .collect())
}

fn device_for_tensor(
    config: &str,
    loading_isq: bool,
) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
    if loading_isq {
        return Ok(Arc::new(|_| DeviceForLoadTensor::Base));
    }
    let blocks = block_of_layer(&Config::from_json(config)?)?;
    let re = Regex::new(LAYER)?;
    Ok(Arc::new(move |name: String| {
        re.captures(&name)
            .and_then(|captures| captures[1].parse::<usize>().ok())
            .and_then(|layer| blocks.get(layer).copied())
            .map_or(DeviceForLoadTensor::Base, DeviceForLoadTensor::Idx)
    }))
}

impl NormalModelLoader for NemoChonkLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        Ok(Box::new(crate::nemochonk::Model::new(
            &Config::from_json(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> Result<bool> {
        Ok(true)
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(CHAT_TEMPLATE.to_string())
    }

    fn default_bos_eos(&self, _config: &str) -> Option<(String, String)> {
        Some((BOS.to_string(), EOS.to_string()))
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        device_for_tensor(config, loading_isq)
    }
}

impl IsqModelLoader for NemoChonkLoader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[r"^tok_embeddings\.weight$", r"^output\.weight$"])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        let modules = [
            r"attention\.(?:wq|wk|wv|wo|wo_gate|w_beta|w_decay)",
            r"attention\.indexer\.(?:wk|wq_b|weights_proj)",
            r"ffn\.ffn\.(?:w1|w2)",
            r"shared_experts\.(?:w1|w2)",
            r"routed_expert_(?:down|up)_proj",
            EXPERTS,
        ];
        let mut patterns = vec![
            r"^output\.weight$".to_string(),
            r"^mtp_linear\.weight$".to_string(),
        ];
        patterns.extend(modules.map(|module| format!(r"{ANY_LAYER}\.{module}\.weight$")));
        isq_regexes(&patterns)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[format!(r"{ANY_LAYER}\.{EXPERTS}\.weight$")])
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }
}

impl DeviceMappedModelLoader for NemoChonkLoader {
    // the MTP layer follows the stack, as a GGUF numbers it
    fn checkpoint_layer_groups(&self, config: &str) -> Result<Option<Vec<usize>>> {
        let cfg = Config::from_json(config)?;
        let mut groups = block_of_layer(&cfg)?;
        groups.extend(std::iter::repeat_n(cfg.blocks()?.len(), cfg.mtp_layers()));
        Ok(Some(groups))
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        let (embed_pack, head_pack) = language_model_pack_factors(
            quantization,
            EMBEDDINGS,
            HEAD,
            cfg.tied_embeddings,
            dtype,
            weight_pack_factor,
        )?;
        let rows = cfg.dim * cfg.vocab_size;
        let head = match cfg.tied_embeddings {
            true => 0,
            false => rows / head_pack,
        };
        let mtp = self
            .non_mapped_layer_sizes_in_bytes(config, dtype, weight_pack_factor)?
            .iter()
            .sum::<usize>();
        Ok((rows / embed_pack + head + cfg.dim) * dtype.size_in_bytes() + mtp)
    }

    fn non_mapped_layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
    ) -> Result<Vec<usize>> {
        let cfg = Config::from_json(config)?;
        let sizing = Sizing {
            cfg: &cfg,
            dtype,
            pack: weight_pack_factor,
        };
        Ok(vec![sizing.mtp(); cfg.mtp_layers()])
    }

    fn mtp_head_expert_weights(&self, config: &str) -> Result<Vec<String>> {
        let cfg = Config::from_json(config)?;
        let experts = format!("{}.experts", crate::nemochonk::config::MTP_LAYER);
        Ok(match cfg.mtp_layers() {
            0 => Vec::new(),
            _ => ["w1", "w2"]
                .map(|stack| format!("{experts}.{stack}.weight"))
                .to_vec(),
        })
    }

    fn prompt_activation_bytes_per_token(&self, config: &str) -> Result<Option<usize>> {
        let cfg = Config::from_json(config)?;
        Ok(Some(
            inference_nn::loaders::moe_prompt_activation_bytes_per_token(
                cfg.moe.num_experts_per_tok,
                cfg.moe.expert_latent_dim,
                cfg.moe.expert_hidden_dim,
                cfg.dim,
            ),
        ))
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Config::from_json(config)?;
        let sizing = Sizing {
            cfg: &cfg,
            dtype,
            pack: weight_pack_factor,
        };
        Ok(cfg.blocks()?.iter().map(|b| sizing.block(b)).collect())
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        Ok(Config::from_json(config)?.blocks()?.len())
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        // the conv windows counted in f32, which the model's dtype is not known to undercut
        Ok(Box::new(
            Config::from_json(config)?.paged_kv_config(DType::F32)?,
        ))
    }
}

/// `NemoChonkVlLoader`'s prompts: the chat template places the images.
pub struct NemoChonkVlPrefixer;

impl MultimodalPromptPrefixer for NemoChonkVlPrefixer {}

impl MultimodalModelLoader for NemoChonkVlLoader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(VlModel::new(
            &Config::from_json(config)?,
            vb,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Config::from_json(config)?))
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn default_chat_template(&self, _config: &str) -> Option<String> {
        Some(CHAT_TEMPLATE.to_string())
    }

    fn default_bos_eos(&self, _config: &str) -> Option<(String, String)> {
        Some((BOS.to_string(), EOS.to_string()))
    }

    fn modalities(&self, _config: &str) -> Result<Modalities> {
        Ok(Modalities {
            input: vec![SupportedModality::Text, SupportedModality::Vision],
            output: vec![SupportedModality::Text],
        })
    }

    fn prefixer(&self, _config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        Arc::new(NemoChonkVlPrefixer)
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        device_for_tensor(config, loading_isq)
    }
}

impl IsqModelLoader for NemoChonkVlLoader {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        NemoChonkLoader.promoted_isq_predicates(config)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        NemoChonkLoader.isq_layer_regexes(config)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        NemoChonkLoader.immediate_isq_predicates(config)
    }

    fn isq_layer_regexes_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        NemoChonkLoader.isq_layer_regexes_moqe(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        NemoChonkLoader.immediate_isq_predicates_moqe(config)
    }
}

impl DeviceMappedModelLoader for NemoChonkVlLoader {
    fn checkpoint_layer_groups(&self, config: &str) -> Result<Option<Vec<usize>>> {
        NemoChonkLoader.checkpoint_layer_groups(config)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        _params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        // images are encoded one at a time
        Ok(Config::from_json(config)?.vision()?.tower().max_act_elems())
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Config::from_json(config)?;
        let vision = cfg.vision()?;
        let tower = vision.tower().weight_elems() + vision.projector(&cfg).weight_elems();
        let text = NemoChonkLoader.non_mapped_size_in_bytes(
            config,
            dtype,
            weight_pack_factor,
            quantization,
            matformer_config,
        )?;
        Ok(text + tower * dtype.size_in_bytes())
    }

    fn non_mapped_layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
    ) -> Result<Vec<usize>> {
        NemoChonkLoader.non_mapped_layer_sizes_in_bytes(config, dtype, weight_pack_factor)
    }

    fn mtp_head_expert_weights(&self, config: &str) -> Result<Vec<String>> {
        NemoChonkLoader.mtp_head_expert_weights(config)
    }

    fn prompt_activation_bytes_per_token(&self, config: &str) -> Result<Option<usize>> {
        NemoChonkLoader.prompt_activation_bytes_per_token(config)
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: PackFactor,
        matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        NemoChonkLoader.layer_sizes_in_bytes(config, dtype, weight_pack_factor, matformer_config)
    }

    fn num_layers(&self, config: &str) -> Result<usize> {
        NemoChonkLoader.num_layers(config)
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        NemoChonkLoader.model_config(config)
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
