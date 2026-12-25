//! A UQFF written from a MatFormer slice, read back with no other weights.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, atomic::AtomicUsize};

use anyhow::Result;
use inference_nn::{
    attention::FlashParams,
    device_map::{DeviceMapper, DummyDeviceMapper},
    loaders::IsqModelLoader,
    matformer::{MatformerConfig, MatformerSliceConfig, Slice},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata},
    paged_attention::AttentionImplementation,
    testing::{PROMPT, metadata, synthesized, wrap},
    utils::normal::TryIntoDType,
};
use inference_quant::{
    Comm, ImmediateIsqConfig, IsqCaptureMode, IsqExecutorConfig, IsqType, PackFactor, QuantMethod,
    QuantizeOntoGuard, QuantizedWeightSource, Shard, ShardedVarBuilder, clear_immediate_isq,
    create_isq_executor, set_immediate_isq_config,
};
use inference_tensor::{DType, Device, Tensor};
use serde_json::json;

use super::{config::Gemma3nTextConfig, text::TextModel};
use crate::loaders::Gemma3nLoader;

const PREFIX: &str = "model.language_model";
const LAYERS: usize = 24;
const SHARED_KV_LAYERS: usize = 4;
const SKIPPED: [usize; 2] = [20, 21];
const FFN: usize = 128;
const ISQ: Option<IsqType> = Some(IsqType::Q8_0);
const QUANTIZED: &str = "gguf";
const LOGIT_TOLERANCE: f32 = 1e-5;

/// The quantized layers a UQFF holds, by name.
struct WrittenLayers(HashMap<String, Arc<dyn QuantMethod>>);

impl QuantizedWeightSource for WrittenLayers {
    fn contains(&self, name: &str) -> bool {
        name.strip_suffix(".weight")
            .is_some_and(|key| self.0.contains_key(key))
    }
    fn load_linear(
        &self,
        key: &str,
        _device: &Device,
        _shard: Shard,
    ) -> inference_tensor::Result<Option<Arc<dyn QuantMethod>>> {
        Ok(self.0.get(key).cloned())
    }
    fn load_optional_tensor(
        &self,
        _name: &str,
        _device: &Device,
    ) -> inference_tensor::Result<Option<Tensor>> {
        Ok(None)
    }
    fn shard_alignment(&self, _key: &str) -> inference_tensor::Result<usize> {
        Ok(1)
    }
    fn pack_factor(&self, _dtype: DType) -> inference_tensor::Result<PackFactor> {
        Ok(PackFactor::ONE)
    }
    fn pack_factor_for(
        &self,
        _key: &str,
        _dtype: DType,
    ) -> inference_tensor::Result<Option<PackFactor>> {
        Ok(None)
    }
}

fn config() -> Gemma3nTextConfig {
    let layer_type = |layer: usize| match layer % 5 {
        4 => "full_attention",
        _ => "sliding_attention",
    };
    let config = json!({
        "hidden_size": 64, "head_dim": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
        "intermediate_size": vec![FFN; LAYERS], "num_hidden_layers": LAYERS,
        "num_kv_shared_layers": SHARED_KV_LAYERS, "layer_types": (0..LAYERS).map(layer_type).collect::<Vec<_>>(),
        "vocab_size": 64, "vocab_size_per_layer_input": 64, "hidden_size_per_layer_input": 32,
        "sliding_window": 16, "max_position_embeddings": 64, "altup_num_inputs": 2, "altup_active_idx": 0,
        "altup_coef_clip": 120.0, "altup_correct_scale": true, "laurel_rank": 32,
        "activation_sparsity_pattern": vec![0.0; LAYERS], "final_logit_softcapping": 30.0,
    });
    serde_json::from_value(config).unwrap()
}

fn slice() -> NormalLoadingMetadata {
    let slice = Slice {
        effective_params: 1.0,
        ffn_hidden_dimensions: (0..LAYERS - SKIPPED.len())
            .map(|layer| if layer % 2 == 0 { FFN } else { FFN / 2 })
            .collect(),
        layers_skipped: Some(SKIPPED.to_vec()),
    };
    let slices = HashMap::from([("small".to_string(), slice)]);
    NormalLoadingMetadata {
        matformer_slicing_config: Some(MatformerSliceConfig::new(
            "small".to_string(),
            Arc::new(MatformerConfig { slices }),
        )),
        ..metadata()
    }
}

fn load_with(
    vb: ShardedVarBuilder,
    metadata: NormalLoadingMetadata,
) -> inference_tensor::Result<TextModel> {
    let eager = AttentionImplementation::Eager;
    TextModel::new(&config(), vb.pp(PREFIX), true, metadata, eager)
}

fn load(vb: ShardedVarBuilder) -> inference_tensor::Result<TextModel> {
    load_with(vb, slice())
}

fn logits(model: &TextModel) -> Result<Vec<f32>> {
    let input = Tensor::new(&PROMPT, &Device::Cpu)?.unsqueeze(0)?;
    let (offsets, context, positions) = ([0], [(0, PROMPT.len())], [PROMPT.len()]);
    let flash_params = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context, &positions, None, &flash_params);
    let embeds = model.embed_tokens(&input)?;
    let logits = model.forward_embeds(&input, &input, embeds, &mut ctx)?;
    Ok(logits.flatten_all()?.to_vec1::<f32>()?)
}

#[test]
fn a_uqff_of_a_slice_loads_alone() -> Result<()> {
    let vb = synthesized(DType::F32, &Device::Cpu);
    let tracker = vb.tracker().clone();
    let quantized = Gemma3nLoader.immediate_isq_predicates("")?;
    let (executor, _) = create_isq_executor(IsqExecutorConfig::new(ISQ));
    set_immediate_isq_config(
        ImmediateIsqConfig::new(ISQ, quantized.clone(), IsqCaptureMode::CaptureAll),
        executor,
    );
    let written = load(vb);
    clear_immediate_isq();
    let written = written?;

    let mut layers = HashMap::new();
    for layer in tracker.get().iter() {
        let name = format!("{}.weight", layer.key);
        if quantized.iter().any(|matches| matches.is_match(&name)) {
            let (count, guard) = (AtomicUsize::new(0), QuantizeOntoGuard::new());
            let plain = layer.ct.resolve()?;
            let layer_isq = plain.apply_isq(ISQ, Device::Cpu, &count, None, guard)?;
            layer.ct.replace(layer_isq);
        }
        layers.insert(layer.key.clone(), layer.ct.resolve()?);
    }
    let quantized = layers.values().filter(|layer| layer.name() == QUANTIZED);
    assert!(quantized.count() > LAYERS);
    let layers = WrittenLayers(layers);
    let plain = written.residual_tensors().into_iter();
    let plain = plain.map(|(name, tensor)| (format!("{PREFIX}.{name}"), tensor));
    let read = load(wrap(plain.collect()).with_weight_source(Arc::new(layers)))?;

    let (want, got) = (logits(&written)?, logits(&read)?);
    assert!(want.iter().any(|logit| logit.abs() > LOGIT_TOLERANCE));
    let error = want.iter().zip(&got).map(|(want, got)| (want - got).abs());
    let error = error.fold(0.0, f32::max);
    assert!(error <= LOGIT_TOLERANCE, "logits moved by {error}");
    Ok(())
}

/// The layers a load asks a place for.
#[derive(Debug, Default)]
struct Asked {
    weights: Mutex<BTreeSet<usize>>,
    devices: Mutex<BTreeSet<usize>>,
    comms: Mutex<BTreeSet<usize>>,
}

#[derive(Debug)]
struct RecordingMapper(DummyDeviceMapper, Arc<Asked>);

impl DeviceMapper for RecordingMapper {
    fn map(&self, input: Tensor, layer: usize) -> inference_tensor::Result<Tensor> {
        self.0.map(input, layer)
    }
    fn set_device(&self, layer: usize, vb: ShardedVarBuilder, isq: bool) -> ShardedVarBuilder {
        self.1.weights.lock().unwrap().insert(layer);
        self.0.set_device(layer, vb, isq)
    }
    fn device_for(&self, layer: usize, isq: bool) -> Option<&Device> {
        self.1.devices.lock().unwrap().insert(layer);
        self.0.device_for(layer, isq)
    }
    fn get_unique_devices(&self) -> Vec<Device> {
        self.0.get_unique_devices()
    }
    fn cast_nm_device(&self, x: &Tensor, isq: bool) -> inference_tensor::Result<Tensor> {
        self.0.cast_nm_device(x, isq)
    }
    fn set_nm_device(&self, vb: ShardedVarBuilder, isq: bool) -> ShardedVarBuilder {
        self.0.set_nm_device(vb, isq)
    }
    fn num_device_mapping_layers(&self) -> usize {
        self.0.num_device_mapping_layers()
    }
    fn get_comm_for(&self, layer: usize) -> inference_tensor::Result<Arc<Comm>> {
        self.1.comms.lock().unwrap().insert(layer);
        self.0.get_comm_for(layer)
    }
    fn get_min_dtype(&self, dtype: &dyn TryIntoDType) -> inference_tensor::Result<DType> {
        self.0.get_min_dtype(dtype)
    }
}

#[test]
fn a_slices_layers_are_placed_by_their_place_in_it() -> Result<()> {
    let nm_device = Device::Cpu;
    let asked = Arc::new(Asked::default());
    let mapper = RecordingMapper(DummyDeviceMapper { nm_device }, asked.clone());
    let metadata = NormalLoadingMetadata {
        mapper: Box::new(mapper),
        ..slice()
    };
    load_with(synthesized(DType::F32, &Device::Cpu), metadata)?;

    let layers = (0..LAYERS - SKIPPED.len()).collect::<BTreeSet<_>>();
    for asked in [&asked.weights, &asked.devices, &asked.comms] {
        assert_eq!(*asked.lock().unwrap(), layers);
    }
    Ok(())
}
