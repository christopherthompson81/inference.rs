mod mappers;
mod mask;
mod peer;

pub use mappers::NcclPipelineParallelMapper;
pub use mappers::{DeviceMapper, DummyDeviceMapper, LayerDeviceMapper, NcclDeviceMapper};
pub use mask::DeviceMappedMask;

use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

use crate::{topology::Topology, utils::debug::DeviceRepr, utils::memory_usage::MemoryUsage};
use inference_quant::log::once_log_info;
use inference_tensor::{Device, DeviceLocation, Result};
use serde::Serialize;
use tracing::info;

use peer::CudaPeerAccess;

type MapperBox = Box<dyn DeviceMapper + Send + Sync>;

#[derive(Debug, Default, inference_json::FromJson, Serialize, Clone)]
pub struct DeviceLayerMapMetadata {
    pub ordinal: usize,
    pub layers: usize,
}

#[derive(Debug, Clone)]
pub enum DeviceMapSetting {
    /// Manual device mapping.
    Map(DeviceMapMetadata),
    /// Automatic device mapping (recommended).
    Auto(AutoDeviceMapParams),
    /// Dummy device mapping for a NCCL pipeline
    DummyNccl { nm_device: Device },
    /// Real device mapping for a NCCL pipeline
    Nccl {
        nm_device: Device,
        comm: Arc<inference_quant::Comm>,
    },
}

#[derive(Debug, Default, inference_json::FromJson, Clone)]
/// Metadata to initialize the device mapper.
pub struct DeviceMapMetadata {
    device_layers: Option<Vec<DeviceLayerMapMetadata>>,
    host_layers: Option<usize>,
}

impl DeviceMapMetadata {
    pub fn from_num_device_layers(device_layers: Vec<DeviceLayerMapMetadata>) -> Self {
        Self {
            device_layers: Some(device_layers),
            host_layers: None,
        }
    }
    /// A device mapper to not map device.
    pub fn dummy() -> Self {
        Self {
            device_layers: None,
            host_layers: None,
        }
    }

    pub fn device_layers(&self) -> Option<&[DeviceLayerMapMetadata]> {
        self.device_layers.as_deref()
    }

    pub fn host_layers(&self) -> Option<usize> {
        self.host_layers
    }

    pub fn to_cli_spec(&self) -> Option<String> {
        let layers = self.device_layers.as_ref()?;
        if layers.is_empty() {
            return None;
        }
        Some(
            layers
                .iter()
                .map(|l| format!("{}:{}", l.ordinal, l.layers))
                .collect::<Vec<_>>()
                .join(";"),
        )
    }

    fn build_mapper(
        &self,
        model_layers: usize,
        device: &Device,
        topology: Option<&Topology>,
        all_devices: &[Device],
    ) -> Result<MapperBox> {
        if let Some(topology) = topology {
            return self.topology_mapper(topology, model_layers, device);
        }

        let Some(device_layers) = &self.device_layers else {
            return Ok(dummy_mapper(device));
        };

        let n_device_layers = device_layers
            .iter()
            .map(|metadata| metadata.layers)
            .sum::<usize>()
            .clamp(0, model_layers);
        let n_host_layers = self
            .host_layers
            .unwrap_or(model_layers.saturating_sub(n_device_layers));
        if n_device_layers + n_host_layers != model_layers {
            inference_tensor::bail!(
                "Expected the total number of GPU ({n_device_layers}) and host layers ({n_host_layers}) to sum to the number of model hidden layers ({model_layers})"
            );
        }
        once_log_info(format!("Model has {model_layers} repeating layers."));

        let mappings = self.manual_mappings(
            model_layers,
            device,
            all_devices,
            device_layers,
            n_device_layers,
            n_host_layers,
        )?;
        log_layer_mappings(&mappings)?;
        layer_mapper(mappings, device)
    }

    fn topology_mapper(
        &self,
        topology: &Topology,
        model_layers: usize,
        device: &Device,
    ) -> Result<MapperBox> {
        if topology.layers.iter().all(|x| x.is_none()) {
            return Ok(dummy_mapper(device));
        }

        let mut mappings = topology
            .layers
            .iter()
            .map(|layer| {
                layer
                    .as_ref()
                    .map(|x| x.device.clone().unwrap_or(device.clone()))
                    .unwrap_or(device.clone())
            })
            .collect::<Vec<_>>();
        // layers past the last the topology names stay with the head
        mappings.resize(mappings.len().max(model_layers), device.clone());

        info!(
            "Loading model according to the following repeating layer mappings based on topology:"
        );
        for (i, dev) in mappings.iter().enumerate() {
            info!("Layer {i}: {}", dev.device_pretty_repr());
        }

        layer_mapper(mappings, device)
    }

    fn manual_mappings(
        &self,
        model_layers: usize,
        device: &Device,
        all_devices: &[Device],
        device_layers: &[DeviceLayerMapMetadata],
        n_device_layers: usize,
        n_host_layers: usize,
    ) -> Result<Vec<Device>> {
        let mut mappings = Vec::with_capacity(model_layers);

        if device_layers.len() == 1 {
            mappings.extend(vec![device.clone(); n_device_layers]);
        } else {
            let original_seed = if !device.is_cpu() {
                Some(device.get_current_seed()?)
            } else {
                None
            };

            for DeviceLayerMapMetadata { ordinal, layers } in device_layers {
                let dev = mapped_device_for_ordinal(device, all_devices, *ordinal)?;
                if let Some(seed) = original_seed {
                    dev.set_seed(seed)?;
                }
                mappings.extend(vec![dev; *layers]);
            }
        }

        mappings.extend(vec![Device::Cpu; n_host_layers]);
        assert_eq!(mappings.len(), model_layers);
        Ok(mappings)
    }
}

impl DeviceMapSetting {
    /// A device mapper to not map device.
    pub fn dummy() -> Self {
        Self::Map(DeviceMapMetadata::dummy())
    }
    pub fn into_mapper(
        &self,
        model_layers: usize,
        device: &Device,
        topology: Option<&Topology>,
        all_devices: &[Device],
    ) -> Result<Box<dyn DeviceMapper + Send + Sync>> {
        match self {
            Self::Nccl { nm_device, comm } => {
                once_log_info("Loading model using a NCCL-parallelized pipeline.");
                Ok(Box::new(NcclDeviceMapper::new(
                    nm_device.clone(),
                    model_layers,
                    Some(comm.clone()),
                )))
            }

            Self::DummyNccl { nm_device } => {
                once_log_info("Loading model using a NCCL-parallelized pipeline.");
                Ok(Box::new(NcclDeviceMapper::new(
                    nm_device.clone(),
                    model_layers,
                    None,
                )))
            }

            Self::Map(metadata) => {
                metadata.build_mapper(model_layers, device, topology, all_devices)
            }
            Self::Auto(_) => {
                inference_tensor::bail!(
                    ".into_mapper does not work on Auto device map, convert it to a Map with the auto device mapper first"
                )
            }
        }
    }
}

fn dummy_mapper(device: &Device) -> MapperBox {
    Box::new(DummyDeviceMapper::new(device.clone()))
}

fn layer_mapper(mappings: Vec<Device>, nm_device: &Device) -> Result<MapperBox> {
    let mut peer_devices = mappings.clone();
    peer_devices.push(nm_device.clone());
    let cuda_peer_access = CudaPeerAccess::new(&peer_devices)?;
    Ok(Box::new(LayerDeviceMapper::new(
        mappings,
        nm_device.clone(),
        cuda_peer_access,
    )))
}

fn mapped_device_for_ordinal(
    device: &Device,
    all_devices: &[Device],
    ordinal: usize,
) -> Result<Device> {
    match device.location() {
        DeviceLocation::Cpu => Ok(Device::Cpu),
        DeviceLocation::Cuda { gpu_id } if gpu_id == ordinal => Ok(device.clone()),
        DeviceLocation::Cuda { .. } => all_devices
            .iter()
            .find(|d| d.is_cuda() && device_ordinal(d) == ordinal)
            .cloned()
            .ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "Could not find cuda device with ordinal {ordinal}"
                ))
            }),
        DeviceLocation::Metal { gpu_id } if gpu_id == ordinal => Ok(device.clone()),
        DeviceLocation::Metal { .. } => Device::new_metal(ordinal),
        DeviceLocation::Vulkan { gpu_id } if gpu_id == ordinal => Ok(device.clone()),
        DeviceLocation::Vulkan { .. } => Device::new_vulkan(ordinal),
    }
}

fn device_ordinal(device: &Device) -> usize {
    match device.location() {
        DeviceLocation::Cpu => 0,
        DeviceLocation::Cuda { gpu_id } => gpu_id,
        DeviceLocation::Metal { gpu_id } => gpu_id,
        DeviceLocation::Vulkan { gpu_id } => gpu_id,
    }
}

fn log_layer_mappings(mappings: &[Device]) -> Result<()> {
    if mappings.is_empty() {
        return Ok(());
    }

    once_log_info("Loading model according to the following repeating layer mappings:");
    let mut start_index = 0;
    let mut current_dev = &mappings[0];

    for (i, variant) in mappings.iter().enumerate().skip(1) {
        if !variant.same_device(current_dev) {
            log_layer_mapping_range(start_index, i - 1, current_dev)?;
            start_index = i;
            current_dev = variant;
        }
    }

    log_layer_mapping_range(start_index, mappings.len() - 1, current_dev)
}

fn log_layer_mapping_range(start_index: usize, end_index: usize, device: &Device) -> Result<()> {
    once_log_info(format!(
        "Layers {}-{}: {} ({} GB)",
        start_index,
        end_index,
        device.device_pretty_repr(),
        MemoryUsage
            .query(device)?
            .total()
            .div_ceil(1024 * 1024 * 1024),
    ));
    Ok(())
}

/// One `make(device)` per distinct device that layers `0..num_layers` map to; unmapped layers use `fallback`.
pub fn per_layer_device<T>(
    mapper: &(impl DeviceMapper + ?Sized),
    num_layers: usize,
    fallback: &Device,
    mut make: impl FnMut(&Device) -> Result<T>,
) -> Result<HashMap<DeviceLocation, Arc<T>>> {
    let mut out = HashMap::new();
    for layer in 0..num_layers {
        let device = mapper.device_for(layer, false).unwrap_or(fallback);
        if let Entry::Vacant(e) = out.entry(device.location()) {
            e.insert(Arc::new(make(device)?));
        }
    }
    Ok(out)
}

/// Get all devices on the same device type but different ordinals
pub fn get_all_similar_devices(base: &Device) -> Result<Vec<Device>> {
    let mut devices = Vec::new();
    match base {
        Device::Cpu => return Ok(vec![Device::Cpu]),
        // the backend drives one device
        Device::Vulkan(_) => return Ok(vec![base.clone()]),
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let DeviceLocation::Cuda { gpu_id: base_ord } = base.location() else {
                inference_tensor::bail!("location and device do not match");
            };
            for ord in 0..inference_tensor::cuda_backend::device_count()? {
                if ord == base_ord {
                    devices.push(base.clone());
                    continue;
                }
                // a device this build has no kernels for is left out rather than ending the list
                match Device::new_cuda(ord) {
                    Ok(dev) => devices.push(dev),
                    Err(err) => tracing::warn!("Skipping cuda:{ord}: {err}"),
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        Device::Cuda(_) => devices.push(base.clone()),
        #[cfg(not(feature = "metal"))]
        Device::Metal(_) => {
            inference_tensor::bail!("Not compiled with metal features, but have a metal device.");
        }
        #[cfg(feature = "metal")]
        Device::Metal(_) => {
            #[cfg(feature = "metal")]
            let total_ords = candle_metal_kernels::metal::Device::all().len();
            #[cfg(not(feature = "metal"))]
            let total_ords = 0;
            let mut ord = 0;
            let DeviceLocation::Metal { gpu_id: base_ord } = base.location() else {
                inference_tensor::bail!("location and device do not match");
            };
            loop {
                if base_ord == ord {
                    devices.push(base.clone());
                    ord += 1;
                    continue;
                }
                if total_ords == ord {
                    break;
                }
                if let Ok(dev) = Device::new_metal(ord) {
                    devices.push(dev);
                    ord += 1;
                } else {
                    break;
                }
            }
        }
    }
    Ok(devices)
}

#[derive(Debug, Clone)]
pub enum AutoDeviceMapParams {
    Text {
        max_seq_len: usize,
        max_batch_size: usize,
    },
    Multimodal {
        max_seq_len: usize,
        max_batch_size: usize,
        max_image_shape: (usize, usize),
        max_num_images: usize,
    },
}

impl AutoDeviceMapParams {
    pub fn maybe_promote_to_multimodal(&self) -> Self {
        match *self {
            Self::Text {
                max_seq_len,
                max_batch_size,
            } => Self::Multimodal {
                max_seq_len,
                max_batch_size,
                max_image_shape: (
                    Self::DEFAULT_MAX_IMAGE_LENGTH,
                    Self::DEFAULT_MAX_IMAGE_LENGTH,
                ),
                max_num_images: Self::DEFAULT_MAX_NUM_IMAGES,
            },
            Self::Multimodal {
                max_seq_len,
                max_batch_size,
                max_image_shape,
                max_num_images,
            } => Self::Multimodal {
                max_seq_len,
                max_batch_size,
                max_image_shape,
                max_num_images,
            },
        }
    }

    pub fn with_max_seq_len(&self, tokens: usize) -> Self {
        let mut params = self.clone();
        match &mut params {
            Self::Text { max_seq_len, .. } | Self::Multimodal { max_seq_len, .. } => {
                *max_seq_len = tokens
            }
        }
        params
    }

    pub fn max_seq_len(&self) -> usize {
        match self {
            Self::Text { max_seq_len, .. } | Self::Multimodal { max_seq_len, .. } => *max_seq_len,
        }
    }

    pub fn max_batch_size(&self) -> usize {
        match self {
            Self::Text { max_batch_size, .. } | Self::Multimodal { max_batch_size, .. } => {
                *max_batch_size
            }
        }
    }
}

impl std::fmt::Display for AutoDeviceMapParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text {
                max_seq_len,
                max_batch_size,
            } => write!(
                f,
                "text[max_seq_len: {max_seq_len}, max_batch_size: {max_batch_size}]"
            ),
            Self::Multimodal {
                max_seq_len,
                max_batch_size,
                max_image_shape,
                max_num_images,
            } => write!(
                f,
                "multimodal[max_seq_len: {max_seq_len}, max_batch_size: {max_batch_size}, max_image_shape: {max_image_shape:?}, max_num_images: {max_num_images}]"
            ),
        }
    }
}

impl AutoDeviceMapParams {
    // Default max sequence length for memory estimation when not specified
    pub const DEFAULT_MAX_SEQ_LEN: usize = 4 * 1024;
    pub const DEFAULT_MAX_BATCH_SIZE: usize = 1;
    pub const DEFAULT_MAX_NUM_IMAGES: usize = 1;
    pub const DEFAULT_MAX_IMAGE_LENGTH: usize = 1024;

    pub fn default_text() -> Self {
        Self::Text {
            max_seq_len: Self::DEFAULT_MAX_SEQ_LEN,
            max_batch_size: Self::DEFAULT_MAX_BATCH_SIZE,
        }
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::{Device, DeviceLocation};

    use super::{LayerDeviceMapper, peer::CudaPeerAccess, per_layer_device};

    #[test]
    fn unmapped_layers_fall_back_and_devices_build_once() -> inference_tensor::Result<()> {
        let mapper = LayerDeviceMapper::new(
            vec![Device::Cpu, Device::Cpu],
            Device::Cpu,
            CudaPeerAccess::new(&[])?,
        );
        let mut built = 0;
        let map = per_layer_device(&mapper, 3, &Device::Cpu, |_| {
            built += 1;
            Ok(built)
        })?;
        assert_eq!(built, 1);
        assert_eq!(map.len(), 1);
        assert_eq!(*map[&DeviceLocation::Cpu], 1);
        Ok(())
    }

    #[test]
    fn a_topology_of_fewer_layers_maps_the_rest_too() -> anyhow::Result<()> {
        let topology = crate::topology::Topology::from_str("0-2:\n  device: cpu\n")?;
        let map = super::DeviceMapSetting::dummy();
        let mapper = map.into_mapper(5, &Device::Cpu, Some(&topology), &[])?;
        assert!((0..5).all(|layer| mapper.device_for(layer, false).is_some()));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn one_value_per_distinct_device() -> inference_tensor::Result<()> {
        skip_without_cuda!();
        let cuda = Device::new_cuda(0)?;
        let mapper = LayerDeviceMapper::new(
            vec![Device::Cpu, cuda.clone()],
            Device::Cpu,
            CudaPeerAccess::new(std::slice::from_ref(&cuda))?,
        );
        let mut seen = Vec::new();
        // layer 2 is unmapped, so it lands on the CPU fallback that layer 0 already built
        let map = per_layer_device(&mapper, 3, &Device::Cpu, |device| {
            seen.push(device.location());
            Ok(())
        })?;
        assert_eq!(seen, vec![DeviceLocation::Cpu, cuda.location()]);
        assert_eq!(map.len(), 2);
        Ok(())
    }
}
