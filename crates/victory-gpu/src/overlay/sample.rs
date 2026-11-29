//! The numbers behind the performance panel that the overlay's own thread
//! takes every 500 ms: CPU, RAM, commit and video memory. The frame figures
//! come from the present (`host::panel`) through `overlay::publish`.

use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

/// One reading of everything the panel shows. `None`: not known (yet).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Stats {
    pub fps: Option<f64>,
    pub ms: Option<f64>,
    /// Frame times in ms, oldest first.
    pub history_ms: Vec<f32>,
    pub gpu_ms: Option<f64>,
    pub submit_ms: Option<f64>,
    pub draws: Option<u64>,
    /// Draws dropped since the last reading the panel took.
    pub dropped: u64,
    /// CPU use of the whole system, in percent.
    pub cpu_pct: Option<f64>,
    /// The busiest core, in percent.
    pub core_pct: Option<f64>,
    /// The presented image's size.
    pub size: (u32, u32),
    /// The window's client area, if known.
    pub window: Option<(u32, u32)>,
    /// Bytes.
    pub ram_used: Option<u64>,
    pub ram_total: Option<u64>,
    /// The process's private bytes.
    pub commit: Option<u64>,
    pub vram_used: Option<u64>,
    pub vram_budget: Option<u64>,
    /// Ray tracing: `None` not asked for, `Some(running)` asked for.
    pub rays: Option<bool>,
    /// The console the title was told it runs on.
    pub console: crate::console::Console,
    /// Frames per second on screen with frame generation; `None`: it is off.
    pub shown_fps: Option<f64>,
}

/// Whether `VICTORY_BVH_BUILDER=1` asked for the ray-tracing builder (the same
/// condition as `pipeline::builder_runs`, read once).
fn rays_asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

pub(crate) struct Sampler {
    cpu: crate::host::panel::CpuMeter,
}

impl Sampler {
    pub(crate) fn new() -> Self {
        Self { cpu: crate::host::panel::CpuMeter::default() }
    }

    /// Fills in what this thread measures; the rest of `s` is left as it is.
    pub(crate) fn fill(&mut self, s: &mut Stats) {
        self.cpu.sample();
        // No cores yet (the first look, or the query failed): not known, not 0%.
        s.cpu_pct = (!self.cpu.cores_pct.is_empty()).then(|| f64::from(self.cpu.total_pct));
        s.core_pct = self.cpu.cores_pct.iter().copied().reduce(f32::max).map(f64::from);

        if let Some((used, total)) = system_ram() {
            s.ram_used = Some(used);
            s.ram_total = Some(total);
        }
        s.commit = Some(crate::host::panel::process_private_bytes()).filter(|&b| b > 0);

        s.rays = rays_asked().then(crate::pipeline::builder_running);
        s.console = crate::console::current();

        // Video memory: the card's own group, budget then use.
        if let Some([own, _]) = crate::host::host().and_then(|h| h.video_memory_groups()) {
            s.vram_budget = Some(own[0]);
            s.vram_used = Some(own[1]);
        }
    }
}

/// `(used, total)` physical RAM in bytes.
fn system_ram() -> Option<(u64, u64)> {
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    (ok && m.ullTotalPhys > 0).then(|| (m.ullTotalPhys.saturating_sub(m.ullAvailPhys), m.ullTotalPhys))
}
