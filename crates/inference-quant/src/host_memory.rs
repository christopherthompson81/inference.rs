use sysinfo::System;

/// The machine's RAM in bytes: all of it, and what a load can take without pushing other processes' data into swap.
#[derive(Clone, Copy, Debug)]
pub struct HostMemory {
    pub total: u64,
    pub available: u64,
}

pub fn host_memory() -> HostMemory {
    let mut sys = System::new();
    sys.refresh_memory();
    HostMemory {
        total: sys.total_memory(),
        available: available_bytes(&sys),
    }
}

#[cfg(target_vendor = "apple")]
fn available_bytes(sys: &System) -> u64 {
    apple::available_bytes().unwrap_or_else(|| sys.available_memory())
}

#[cfg(not(target_vendor = "apple"))]
fn available_bytes(sys: &System) -> u64 {
    sys.available_memory()
}

// sysinfo's count is wrong here: up to 0.38.2 it subtracts the compressor's pages from counts that never held them,
// down to 0, and from 0.38.3 it adds every active page
#[cfg(target_vendor = "apple")]
mod apple {
    use libc::vm_statistics64;

    // Free pages, the file cache and purgeable pages, as Activity Monitor counts them (free plus cached files).
    // Inactive pages stay out: the file-backed ones are in the cache count, the rest must be compressed or swapped.
    fn available_pages(stat: &vm_statistics64) -> u64 {
        // free_count and external_page_count both hold the speculative pages
        u64::from(stat.free_count.saturating_sub(stat.speculative_count))
            + u64::from(stat.external_page_count)
            + u64::from(stat.purgeable_count)
    }

    pub(super) fn available_bytes() -> Option<u64> {
        let mut stat = unsafe { std::mem::zeroed::<vm_statistics64>() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        #[allow(deprecated)]
        let status = unsafe {
            libc::host_statistics64(
                libc::mach_host_self(),
                libc::HOST_VM_INFO64,
                (&raw mut stat).cast(),
                &mut count,
            )
        };
        let page_size = u64::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
        (status == libc::KERN_SUCCESS).then(|| available_pages(&stat) * page_size)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn stat() -> vm_statistics64 {
            vm_statistics64 {
                free_count: 107_000,
                speculative_count: 7_000,
                active_count: 300_000,
                inactive_count: 290_000,
                external_page_count: 200_000,
                internal_page_count: 397_000,
                purgeable_count: 3_000,
                wire_count: 226_000,
                compressor_page_count: 400_000,
                ..unsafe { std::mem::zeroed() }
            }
        }

        #[test]
        fn a_large_compressor_leaves_the_available_pages_alone() {
            let mut stat = stat();
            // free + inactive + purgeable - compressor is 0 here
            assert_eq!(available_pages(&stat), 303_000);
            stat.compressor_page_count = 0;
            assert_eq!(available_pages(&stat), 303_000);
        }

        #[test]
        fn speculative_pages_count_once_and_anonymous_pages_not_at_all() {
            let mut stat = stat();
            // read ahead from disk: free pages become speculative, file-backed ones
            stat.speculative_count += 50_000;
            stat.external_page_count += 50_000;
            assert_eq!(available_pages(&stat), 303_000);
            stat.active_count -= 100_000;
            stat.inactive_count += 100_000;
            assert_eq!(available_pages(&stat), 303_000);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::host_memory;

    #[test]
    fn host_memory_is_within_the_machine() {
        let memory = host_memory();
        assert!(memory.available > 0, "{memory:?}");
        assert!(memory.available < memory.total, "{memory:?}");
    }
}
