// Prevents a console window from opening on Windows when running the application.
#![windows_subsystem = "windows"]

// The different visual effects that can be displayed in the application.
#[derive(Clone, Copy, PartialEq)]

// An enumeration of the different visual effects that can be displayed in the application.
enum Effect {
    Waveform,
    Bars,
    Dots,
    PeakCaps,
    MirroredBars,
    Blocks,
    GlowBars,
    BassPulse,
    RadialSpectrum,
    FallingSparks,
    Rain,
    EqualizerCity,
    CometTrails,
    StarfieldWarp,
    LiquidBlobs,
    Aurora,
    Rally,
}

// The main entry point of the application, which initializes the audio capture loop and starts the GUI.
use std::{
    fs,
    path::PathBuf,
    collections::VecDeque,
    sync::mpsc::{self, Receiver, SyncSender, TrySendError},
    thread,
    time::Duration,
};

use eframe::egui;
use rustfft::{num_complex::Complex, FftPlanner};
use wasapi::{
    initialize_mta, DeviceEnumerator, Direction, SampleType, StreamMode, WaveFormat,
};

const FFT_SIZE: usize = 1024; // The size of the FFT window, which determines the frequency resolution of the analysis.
const BAND_COUNT: usize = 48; // The number of frequency bands to analyze and visualize.
const SAMPLE_RATE: f32 = 48_000.0; // The sample rate of the audio stream, in Hz.
const FFT_HOP: usize = FFT_SIZE / 2; // 50% overlap

// Start the audio capture loop in a separate thread and return a receiver for the audio levels.
fn start_loopback() -> Receiver<[f32; BAND_COUNT]> {
    let (tx, rx) = mpsc::sync_channel(1);

    thread::spawn(move || {
        if let Err(err) = capture_loop(tx) {
            eprintln!("WASAPI loopback capture stopped: {err}");
        }
    });

    rx
}

// Determine the path to the file that stores the window position for persistence across runs.
fn position_file() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("visualizer-position.txt")))
        .unwrap_or_else(|| PathBuf::from("visualizer-position.txt"))
}

// Load the window position from a file, if it exists.
fn load_position() -> Option<[f32; 2]> {
    let text = fs::read_to_string(position_file()).ok()?;
    let mut parts = text.split_whitespace();
    let x = parts.next()?.parse::<f32>().ok()?;
    let y = parts.next()?.parse::<f32>().ok()?;
    Some([x, y])
}

// Save the window position to a file for persistence across runs.
fn make_band_ranges() -> Vec<(usize, usize)> {
    let nyquist_bin = FFT_SIZE / 2;
    let mut ranges = Vec::with_capacity(BAND_COUNT);

    for band in 0..BAND_COUNT {
        let low_hz = 40.0
            * (SAMPLE_RATE / 2.0 / 40.0).powf(band as f32 / BAND_COUNT as f32);
        let high_hz = 40.0
            * (SAMPLE_RATE / 2.0 / 40.0).powf((band + 1) as f32 / BAND_COUNT as f32);

        let low_bin =
            ((low_hz * FFT_SIZE as f32 / SAMPLE_RATE) as usize).clamp(1, nyquist_bin - 1);
        let high_bin = ((high_hz * FFT_SIZE as f32 / SAMPLE_RATE) as usize)
            .clamp(low_bin + 1, nyquist_bin);

        ranges.push((low_bin, high_bin));
    }

    ranges
}

// The main audio capture loop that reads audio data from the default render device, performs FFT analysis, and sends the resulting frequency band levels to the main application thread.
fn capture_loop(tx: SyncSender<[f32; BAND_COUNT]>)
    -> Result<(), Box<dyn std::error::Error>>
{
    initialize_mta().ok().expect("COM initialization failed");

    let enumerator = DeviceEnumerator::new()?;
    let device = enumerator.get_default_device(Direction::Render)?;
    let mut client = device.get_iaudioclient()?;

    let format = WaveFormat::new(32, 32, SampleType::Float, 48_000, 2, None);
    let (_default_period, min_period) = client.get_device_period()?;

    client.initialize_client(
        &format,
        Direction::Capture,
        StreamMode::EventsShared {
            autoconvert: true,
            buffer_duration_hns: min_period,
        },
        None,
    )?;

    let event = client.set_get_eventhandle()?;
    let capture = client.get_audiocaptureclient()?;

    let mut bytes = VecDeque::<u8>::new();
    let mut samples = VecDeque::<f32>::with_capacity(FFT_SIZE);
    let mut samples_since_fft = 0usize;

    let window: Vec<f32> = (0..FFT_SIZE)
        .map(|i| {
            0.5 - 0.5
                * (2.0 * std::f32::consts::PI * i as f32 / (FFT_SIZE - 1) as f32).cos()
        })
        .collect();

    let band_ranges = make_band_ranges();
    let mut spectrum = vec![Complex::new(0.0_f32, 0.0_f32); FFT_SIZE];
    let mut bands = [0.0_f32; BAND_COUNT];

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    client.start_stream()?;

    loop {
        capture.read_from_device_to_deque(&mut bytes)?;

        // Each stereo frame contains two 32-bit float samples.
        let usable_bytes = bytes.len() - (bytes.len() % 8);

        for _ in 0..(usable_bytes / 8) {
            let mut frame = [0_u8; 8];
            for byte in &mut frame {
                *byte = bytes.pop_front().unwrap();
            }

            let left = f32::from_le_bytes(frame[0..4].try_into()?);
            let right = f32::from_le_bytes(frame[4..8].try_into()?);

            samples.push_back((left + right) * 0.5);
            samples_since_fft += 1;

            while samples.len() > FFT_SIZE {
                samples.pop_front();
            }
        }

        if samples.len() == FFT_SIZE && samples_since_fft >= FFT_HOP {
            samples_since_fft %= FFT_HOP;

            for (i, (&sample, bin)) in samples.iter().zip(spectrum.iter_mut()).enumerate() {
                bin.re = sample * window[i];
                bin.im = 0.0;
            }

            fft.process(&mut spectrum);

            for (level, &(low_bin, high_bin)) in bands.iter_mut().zip(&band_ranges) {
                let peak_squared = spectrum[low_bin..high_bin]
                    .iter()
                    .map(|value| value.norm_sqr())
                    .fold(0.0_f32, f32::max);

                *level = (peak_squared.sqrt() * 12.0).clamp(0.0, 1.0);
            }

            match tx.try_send(bands) {
                Ok(()) | Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => return Ok(()),
            }
        }

        let _ = event.wait_for_event(100_000);
    }
}

// The main application state, including the audio levels, visual effect state, and various effect-specific data.
struct App {
    show_waveform_colors: bool,
    waveform_start: egui::Color32,
    waveform_end: egui::Color32,
    levels: Receiver<[f32; BAND_COUNT]>,
    bands: [f32; BAND_COUNT],
    previous_bands: [f32; BAND_COUNT],
    sparks: Vec<Spark>,
    peaks: [f32; BAND_COUNT],
    last_saved_position: Option<[i32; 2]>,
    effect: Effect,
    rain_drops: Vec<RainDrop>,
    comets: Vec<Comet>,
    stars: Vec<Star>,
}

// A spark in the falling sparks effect, with a position, velocity, life, maximum life, and color.
struct Spark {
    pos: egui::Pos2,
    velocity: egui::Vec2,
    life: f32,
    max_life: f32,
    color: egui::Color32,
}

// A raindrop in the rain effect, with an x position, a speed, a y offset, and a band index.
struct RainDrop {
    x: f32,
    speed: f32,
    y_offset: f32,
    band: usize,
}

// A comet in the comet trail effect, with a speed, an x offset, and a y position.
struct Comet {
    speed: f32,
    x_offset: f32,
    y: f32,
}

// A star in the starfield effect, with a direction and a starting radius.
struct Star {
    direction: egui::Vec2,
    start_radius: f32,
}

// A simple hash function that produces a pseudo-random float in the range [0, 1) based on an input integer.
fn hash01(n: u32) -> f32 {
    let mut x = n.wrapping_add(1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x as f32 / u32::MAX as f32
}

// Linearly interpolate between two color channel values based on a parameter t in the range [0, 1].
fn lerp_channel(start: u8, end: u8, t: f32) -> u8 {
    (start as f32 + (end as f32 - start as f32) * t.clamp(0.0, 1.0))
        .round() as u8
}

// The main application logic.
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        
        // Frame rate limiting to reduce CPU usage when idle.
        const TARGET_FPS: u64 = 30;
        const FRAME_INTERVAL_MS: u64 = 1000 / TARGET_FPS;
        
        while let Ok(bands) = self.levels.try_recv() {
            self.bands = bands;
        }

        // Update the window position if it has changed.
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                let rect = ui.max_rect();
                let painter = ui.painter();

                // Draw a background gradient.
                let count = self.bands.len();

                if count > 0 {
                    let center_y = rect.center().y + 8.0;
                    let side_padding = 28.0;
                    let usable_width = (rect.width() - side_padding * 2.0).max(1.0);
                    let step = usable_width / count as f32;

                    // Draw FFT bars.
                    match self.effect {

                        // A simple bar effect where each band is represented by a vertical bar, with colors transitioning across the spectrum.
                        Effect::Waveform => {
                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                // Dots at the ends, taller bars toward the middle.
                                let center_weight = (1.0 - ((t - 0.5).abs() / 0.34))
                                    .clamp(0.0, 1.0);

                                if center_weight < 0.12 {
                                    painter.circle_filled(
                                        egui::pos2(x, center_y),
                                        2.4,
                                        color,
                                    );
                                } else {
                                    let height = 8.0 + center_weight * (12.0 + level * 38.0);
                                    let bar = egui::Rect::from_center_size(
                                        egui::pos2(x, center_y),
                                        egui::vec2((step * 0.62).max(3.0), height),
                                    );
                                    painter.rect_filled(bar, 4.0, color);
                                }
                            }
                        }

                        // A classic bar effect where each band is represented by a vertical bar, with colors transitioning across the spectrum.
                        Effect::Bars => {
                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;
                                let height = (level * (rect.height() - 24.0)).max(3.0);

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                let bar = egui::Rect::from_min_size(
                                    egui::pos2(x - step * 0.3, rect.bottom() - 8.0 - height),
                                    egui::vec2((step * 0.6).max(2.0), height),
                                );
                                painter.rect_filled(bar, 3.0, color);
                            }
                        }

                        //  A dotted effect where each band is represented by a single dot, with the size of the dot corresponding to the audio level.
                        Effect::Dots => {
                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;
                                let radius = 2.0 + level * 5.0;

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                painter.circle_filled(
                                    egui::pos2(x, center_y),
                                    radius,
                                    color,
                                );
                            }
                        }

                        // A bar effect with peak caps that jump up immediately and fall gradually, with colors transitioning across the spectrum.
                        Effect::PeakCaps => {
                            let dt = ui.input(|i| i.stable_dt).min(0.05);

                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;
                                let max_height = (rect.height() - 24.0).max(1.0);
                                let height = (level.clamp(0.0, 1.0) * max_height).max(3.0);

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                // Jump up immediately; fall gradually.
                                let peak = &mut self.peaks[i];
                                *peak = peak.max(level);
                                *peak = (*peak - dt * 0.45).max(level);

                                let bar_width = (step * 0.6).max(2.0);
                                let bar_top = rect.bottom() - 8.0 - height;

                                painter.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(x - bar_width * 0.5, bar_top),
                                        egui::vec2(bar_width, height),
                                    ),
                                    3.0,
                                    color,
                                );

                                let peak_y = rect.bottom() - 8.0 - peak.clamp(0.0, 1.0) * max_height;
                                painter.rect_filled(
                                    egui::Rect::from_center_size(
                                        egui::pos2(x, peak_y),
                                        egui::vec2(bar_width + 2.0, 3.0),
                                    ),
                                    1.0,
                                    egui::Color32::WHITE,
                                );
                            }
                        }

                        // A mirrored bar effect where the bars extend both above and below a central line, with colors transitioning across the spectrum.
                        Effect::MirroredBars => {
                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;
                                let half_height = (level.clamp(0.0, 1.0) * (rect.height() * 0.42)).max(2.0);

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                let width = (step * 0.62).max(2.0);

                                painter.rect_filled(
                                    egui::Rect::from_center_size(
                                        egui::pos2(x, center_y - half_height * 0.5),
                                        egui::vec2(width, half_height),
                                    ),
                                    3.0,
                                    color,
                                );
                                painter.rect_filled(
                                    egui::Rect::from_center_size(
                                        egui::pos2(x, center_y + half_height * 0.5),
                                        egui::vec2(width, half_height),
                                    ),
                                    3.0,
                                    color,
                                );
                            }
                        }

                        // A blocky effect where each band is represented by a stack of blocks, with the number of blocks lit up corresponding to the audio level.
                        Effect::Blocks => {
                            let max_blocks = 12;
                            let gap = 2.0;
                            let cell_height = ((rect.height() - 24.0) / max_blocks as f32 - gap).max(2.0);

                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;
                                let lit_blocks = (level.clamp(0.0, 1.0) * max_blocks as f32).ceil() as usize;
                                let width = (step * 0.68).max(2.0);

                                for block in 0..lit_blocks {
                                    let fade = 0.45 + 0.55 * (block as f32 / max_blocks as f32);
                                    let color = egui::Color32::from_rgb(
                                        lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t) * fade as u8,
                                        lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t) * fade as u8,
                                        lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t) * fade as u8,
                                    );

                                    let y = rect.bottom() - 8.0 - (block + 1) as f32 * (cell_height + gap);
                                    painter.rect_filled(
                                        egui::Rect::from_min_size(
                                            egui::pos2(x - width * 0.5, y),
                                            egui::vec2(width, cell_height),
                                        ),
                                        2.0,
                                        color,
                                    );
                                }
                            }
                        }

                        // A glowing bar effect where the bars have a soft glow behind them, with colors transitioning across the spectrum.
                        Effect::GlowBars => {
                            for (i, &level) in self.bands.iter().enumerate() {
                                let t = i as f32 / (count - 1).max(1) as f32;
                                let x = rect.left() + side_padding + (i as f32 + 0.5) * step;
                                let height = (level.clamp(0.0, 1.0) * (rect.height() - 24.0)).max(3.0);

                                let r = lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t);
                                let g = lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t);
                                let b = lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t);

                                let bar_width = (step * 0.6).max(2.0);
                                let bar_top = rect.bottom() - 8.0 - height;

                                // Wide, dim layer behind the main bar.
                                painter.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(x - bar_width * 0.5 - 3.0, bar_top - 2.0),
                                        egui::vec2(bar_width + 6.0, height + 4.0),
                                    ),
                                    6.0,
                                    egui::Color32::from_rgba_unmultiplied(r, g, b, 45),
                                );

                                // Narrow, brighter foreground bar.
                                painter.rect_filled(
                                    egui::Rect::from_min_size(
                                        egui::pos2(x - bar_width * 0.5, bar_top),
                                        egui::vec2(bar_width, height),
                                    ),
                                    3.0,
                                    egui::Color32::from_rgb(r, g, b),
                                );
                            }
                        }

                        // A pulsing effect that responds to the bass frequencies in the audio.
                        Effect::BassPulse => {
                            let bass_count = self.bands.len().min(4);

                            if bass_count > 0 {
                                let bass_level: f32 =
                                    self.bands[..bass_count].iter().copied().sum::<f32>() / bass_count as f32;
                                let pulse: f32 = bass_level.clamp(0.0_f32, 1.0_f32);

                                let center = rect.center();
                                let base_radius: f32 = (rect.height().min(rect.width()) * 0.12_f32).max(8.0_f32);
                                let radius = base_radius + pulse * base_radius * 0.8_f32;

                                let color = egui::Color32::from_rgb(255, 198, 105);
                                let alpha = (30.0_f32 + pulse * 55.0_f32) as u8;
                                let glow = egui::Color32::from_rgba_unmultiplied(
                                    color.r(),
                                    color.g(),
                                    color.b(),
                                    alpha,
                                );

                                painter.circle_filled(center, radius + 10.0_f32, glow);
                                painter.circle_filled(center, radius, color);
                                painter.circle_stroke(
                                    center,
                                    radius + 5.0_f32,
                                    egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                                );
                            }
                        }

                        // A circular spectrum effect where the bars radiate out from the center of the window.
                        Effect::RadialSpectrum => {
                            let band_count = self.bands.len();

                            if band_count > 0 {
                                let center = rect.center();
                                let min_dimension = rect.width().min(rect.height());
                                let inner_radius = min_dimension * 0.18_f32;
                                let max_bar_length = min_dimension * 0.24_f32;

                                painter.circle_stroke(
                                    center,
                                    inner_radius,
                                    egui::Stroke::new(1.0_f32, egui::Color32::from_gray(55)),
                                );

                                for (i, &level) in self.bands.iter().enumerate() {
                                    let t = i as f32 / band_count.max(1) as f32;
                                    let angle = -std::f32::consts::FRAC_PI_2
                                        + t * std::f32::consts::TAU;

                                    let length = 3.0_f32 + level.clamp(0.0_f32, 1.0_f32) * max_bar_length;
                                    let direction = egui::vec2(angle.cos(), angle.sin());

                                    let start = center + direction * inner_radius;
                                    let end = center + direction * (inner_radius + length);

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                    painter.line_segment(
                                        [start, end],
                                        egui::Stroke::new((step * 0.55_f32).max(2.0_f32), color),
                                    );
                                }
                            }
                        }

                        // A fun, chaotic effect that tries to pick a "route" based on the audio.
                        Effect::FallingSparks => {
                            let dt = ui.input(|i| i.stable_dt).min(0.05_f32);
                            let band_count = self.bands.len();

                            // Spawn a spark when a band rises quickly.
                            for i in 0..band_count {
                                let level = self.bands[i].clamp(0.0_f32, 1.0_f32);
                                let previous = self.previous_bands[i];

                                if level > 0.2_f32 && level > previous + 0.04_f32 {
                                    let t = i as f32 / band_count.max(1) as f32;
                                    let x = rect.left() + side_padding + (i as f32 + 0.5_f32) * step;
                                    let y = rect.bottom() - 8.0_f32 - level * (rect.height() - 24.0_f32);

                                    let color = egui::Color32::from_rgb(
                                        lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                        lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                        lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                    );

                                    self.sparks.push(Spark {
                                        pos: egui::pos2(x, y),
                                        velocity: egui::vec2(((i % 5) as f32 - 2.0_f32) * 12.0_f32, -45.0_f32),
                                        life: 0.8_f32,
                                        max_life: 0.8_f32,
                                        color,
                                    });
                                }

                                self.previous_bands[i] = level;
                            }

                            // Move, expire, and draw the sparks.
                            for spark in &mut self.sparks {
                                spark.life -= dt;
                                spark.velocity.y += 90.0_f32 * dt; // Gravity makes them fall.
                                spark.pos += spark.velocity * dt;
                            }

                            self.sparks.retain(|spark| {
                                spark.life > 0.0_f32
                                    && rect.contains(spark.pos)
                            });

                            for spark in &self.sparks {
                                let fade = (spark.life / spark.max_life).clamp(0.0_f32, 1.0_f32);
                                let alpha = (255.0_f32 * fade) as u8;
                                let color = egui::Color32::from_rgba_unmultiplied(
                                    spark.color.r(),
                                    spark.color.g(),
                                    spark.color.b(),
                                    alpha,
                                );

                                painter.circle_filled(spark.pos, 2.0_f32 + fade * 2.0_f32, color);
                            }
                        }

                        // A rain effect where drops fall from the top of the window, with their speed and brightness influenced by the audio levels.
                        Effect::Rain => {
                            let time = ctx.input(|i| i.time) as f32;
                            let width = rect.width();
                            let height = rect.height().max(1.0);

                            for drop in &self.rain_drops {
                                let x = rect.left() + drop.x * width;
                                let y = rect.top()
                                    + (time * drop.speed + drop.y_offset * height)
                                        .rem_euclid(height);
                                let level = self.bands[drop.band];

                                let length = 5.0 + level * 16.0;
                                let alpha = (90.0 + level * 150.0).clamp(0.0, 255.0) as u8;

                                painter.line_segment(
                                    [
                                        egui::pos2(x, y),
                                        egui::pos2(x - 2.0, y + length),
                                    ],
                                    egui::Stroke::new(
                                        1.0 + level * 1.5,
                                        egui::Color32::from_rgba_unmultiplied(120, 190, 255, alpha),
                                    ),
                                );
                            }
                        }

                        // A city skyline effect where buildings rise and fall with the music.
                        Effect::EqualizerCity => {
                            let n = count.max(1);
                            let usable_width = rect.width();
                            let cell_width = usable_width / n as f32;
                            let ground_y = rect.bottom() - 8.0;
                            let max_height = (rect.height() - 24.0).max(1.0);

                            for (i, &level) in self.bands.iter().enumerate() {
                                let level = level.clamp(0.0, 1.0);
                                let x = rect.left() + i as f32 * cell_width;
                                let building_width = (cell_width * 0.78).max(2.0);
                                let building_height = 10.0 + level * max_height;
                                let building = egui::Rect::from_min_size(
                                    egui::pos2(x + (cell_width - building_width) * 0.5, ground_y - building_height),
                                    egui::vec2(building_width, building_height),
                                );

                                let t = i as f32 / n.saturating_sub(1).max(1) as f32;
                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                painter.rect_filled(building, 2.0, color);

                                // Small windows, with brightness following the band level.
                                let window_color = egui::Color32::from_rgba_unmultiplied(
                                    255, 230, 150, (60.0 + level * 190.0) as u8,
                                );
                                let window_size = egui::vec2(
                                    (building_width * 0.18).max(1.0),
                                    2.5,
                                );

                                let mut wy = building.top() + 5.0;
                                while wy + window_size.y < building.bottom() - 3.0 {
                                    let mut wx = building.left() + 3.0;
                                    while wx + window_size.x < building.right() - 2.0 {
                                        painter.rect_filled(
                                            egui::Rect::from_min_size(egui::pos2(wx, wy), window_size),
                                            0.5,
                                            window_color,
                                        );
                                        wx += window_size.x + 3.0;
                                    }
                                    wy += 7.0;
                                }
                            }
                        }

                        // A comet trail effect where comets streak across the screen, leaving fading trails behind them.
                        Effect::CometTrails => {
                            let time = ctx.input(|i| i.time) as f32;
                            let width = rect.width().max(1.0);
                            let height = rect.height();

                            for (i, comet) in self.comets.iter().enumerate() {
                                let level = self.bands[i].clamp(0.0, 1.0);
                                let x = rect.left()
                                    + (time * comet.speed + comet.x_offset * width)
                                        .rem_euclid(width);
                                let y = rect.top() + comet.y * height;

                                let trail_length = 18.0 + level * 55.0;
                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), level),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), level),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), level) ,
                                );

                                // Draw several fading segments behind the comet head.
                                for segment in 0..6 {
                                    let f = segment as f32 / 6.0;
                                    let tail_x = x - f * trail_length;
                                    let alpha = ((1.0 - f) * (100.0 + level * 155.0)) as u8;

                                    painter.line_segment(
                                        [
                                            egui::pos2(tail_x, y),
                                            egui::pos2(tail_x + trail_length / 6.0, y),
                                        ],
                                        egui::Stroke::new(1.0 + level * 2.0, color.gamma_multiply(alpha as f32 / 255.0)),
                                    );
                                }

                                painter.circle_filled(
                                    egui::pos2(x, y),
                                    2.0 + level * 2.5,
                                    color,
                                );
                            }
                        }

                        // A starfield effect that gives the illusion of moving through space.
                        Effect::StarfieldWarp => {
                            let time = ctx.input(|i| i.time) as f32;
                            let center = rect.center();
                            let max_radius = (rect.width().min(rect.height()) * 0.72).max(1.0);
                            let overall = self.bands.iter().copied().sum::<f32>()
                                / self.bands.len().max(1) as f32;
                            let speed = 0.25 + overall.clamp(0.0, 1.0) * 1.8;

                            for star in &self.stars {
                                let phase = (star.start_radius + time * speed).rem_euclid(1.0);
                                let radius = 4.0 + phase * max_radius;

                                let pos = egui::pos2(
                                    center.x + star.direction.x * radius,
                                    center.y + star.direction.y * radius,
                                );

                                if rect.contains(pos) {
                                    let brightness = (70.0 + phase * 185.0) as u8;
                                    let star_color = egui::Color32::from_rgb(
                                        brightness,
                                        brightness,
                                        255,
                                    );
                                    let tail = 4.0 + overall * 28.0;
                                    let inner_radius = (radius - tail).max(0.0);
                                    let start = egui::pos2(
                                        center.x + star.direction.x * inner_radius,
                                        center.y + star.direction.y * inner_radius,
                                    );

                                    painter.line_segment(
                                        [start, pos],
                                        egui::Stroke::new(1.0 + phase * 1.5, star_color),
                                    );
                                }
                            }
                        }

                        // A soft, organic effect that looks like blobs of liquid moving around.
                        Effect::LiquidBlobs => {
                            let time = ctx.input(|i| i.time) as f32;
                            let n = count.max(1);
                            let center = rect.center();
                            let ring_radius = rect.width().min(rect.height()) * 0.24;

                            for (i, &raw_level) in self.bands.iter().enumerate() {
                                let level = raw_level.clamp(0.0, 1.0);
                                let t = i as f32 / n as f32;
                                let angle = t * std::f32::consts::TAU + time * 0.18;

                                let wobble = (time * 1.2 + i as f32 * 0.8).sin() * 10.0;
                                let x = center.x + angle.cos() * (ring_radius + wobble);
                                let y = center.y + angle.sin() * (ring_radius + wobble);
                                let radius = 8.0 + level * 24.0;

                                let color = egui::Color32::from_rgb(
                                    lerp_channel(self.waveform_start.r(), self.waveform_end.r(), t),
                                    lerp_channel(self.waveform_start.g(), self.waveform_end.g(), t),
                                    lerp_channel(self.waveform_start.b(), self.waveform_end.b(), t),
                                );

                                // Two translucent circles give a soft, layered look.
                                painter.circle_filled(
                                    egui::pos2(x, y),
                                    radius,
                                    color.gamma_multiply(0.22),
                                );
                                painter.circle_filled(
                                    egui::pos2(x, y),
                                    radius * 0.55,
                                    color.gamma_multiply(0.65),
                                );
                            }
                        }

                        // A colorful, flowing effect that resembles the aurora borealis.
                        Effect::Aurora => {
                            let time = ctx.input(|i| i.time) as f32;
                            let n = count.max(1);
                            let width = rect.width();
                            let height = rect.height();

                            // Draw a few broad, overlapping aurora ribbons.
                            for ribbon in 0..4 {
                                let mut points = Vec::with_capacity(33);
                                let ribbon_t = ribbon as f32 / 4.0;

                                for step_index in 0..=32 {
                                    let u = step_index as f32 / 32.0;
                                    let x = rect.left() + u * width;

                                    let band_index = ((u * n as f32) as usize).min(n.saturating_sub(1));
                                    let level = self.bands
                                        .get(band_index)
                                        .copied()
                                        .unwrap_or(0.0)
                                        .clamp(0.0, 1.0);

                                    let wave_a = (u * 7.0 + time * 0.45 + ribbon_t * 3.0).sin();
                                    let wave_b = (u * 13.0 - time * 0.28 + ribbon_t * 5.0).sin();

                                    let base_y = rect.top() + height * (0.30 + ribbon_t * 0.38);
                                    let audio_lift = level * height * 0.18;
                                    let y = base_y
                                        + wave_a * height * 0.08
                                        + wave_b * height * 0.035
                                        - audio_lift;

                                    points.push(egui::pos2(x, y));
                                }

                                let color = match ribbon {
                                    0 => egui::Color32::from_rgba_unmultiplied(40, 230, 180, 90),
                                    1 => egui::Color32::from_rgba_unmultiplied(70, 150, 255, 75),
                                    2 => egui::Color32::from_rgba_unmultiplied(170, 90, 255, 65),
                                    _ => egui::Color32::from_rgba_unmultiplied(80, 255, 210, 55),
                                };

                                painter.add(egui::Shape::line(
                                    points,
                                    egui::Stroke::new(3.0 + ribbon_t * 4.0, color),
                                ));
                            }
                        }

                        // A fun, chaotic effect that tries to pick a "route" based on the audio.
                        Effect::Rally => {
                            let n = self.bands.len().max(1);
                            let time = ctx.input(|i| i.time) as f32;
                            let width = rect.width();
                            let height = rect.height();

                            let loudness = self.bands.iter().copied().sum::<f32>()
                                / n as f32;

                            // A simple measure of variation across neighboring bands.
                            let variation = self.bands
                                .windows(2)
                                .map(|pair| (pair[1] - pair[0]).abs())
                                .sum::<f32>()
                                / self.bands.len().saturating_sub(1).max(1) as f32;

                            // Pick one of three routes: low, middle, or high.
                            let route = if loudness > 0.68 {
                                2
                            } else if variation > 0.20 {
                                1
                            } else {
                                0
                            };

                            let route_count = 3;
                            let route_spacing = height * 0.22;
                            let center_y = rect.center().y;

                            // Draw all three winding routes.
                            for route_index in 0..route_count {
                                let lane_offset = (route_index as f32 - 1.0) * route_spacing;
                                let mut points = Vec::with_capacity(41);

                                for step in 0..=40 {
                                    let u = step as f32 / 40.0;
                                    let x = rect.left() + u * width;
                                    let wiggle = (u * 10.0 + time * 0.7 + route_index as f32).sin()
                                        * height * 0.035;

                                    points.push(egui::pos2(
                                        x,
                                        center_y + lane_offset + wiggle,
                                    ));
                                }

                                let color = if route_index == route {
                                    egui::Color32::from_rgb(80, 220, 255)
                                } else {
                                    egui::Color32::from_rgba_unmultiplied(100, 130, 160, 90)
                                };

                                painter.add(egui::Shape::line(
                                    points,
                                    egui::Stroke::new(if route_index == route { 4.0_f32 } else { 2.0_f32 }, color),
                                ));
                            }

                            // Drive left-to-right, wrapping around to the start.
                            let car_u = (time * (0.12 + loudness.clamp(0.0, 1.0) * 0.30)).fract();
                            let car_x = rect.left() + car_u * width;
                            let lane_offset = (route as f32 - 1.0) * route_spacing;
                            let car_y = center_y
                                + lane_offset
                                + (car_u * 10.0 + time * 0.7 + route as f32).sin() * height * 0.035;

                            // Simple top-down car: body plus windshield.
                            let car_size = egui::vec2(22.0, 12.0);
                            let car_rect = egui::Rect::from_center_size(
                                egui::pos2(car_x, car_y),
                                car_size,
                            );

                            painter.rect_filled(car_rect, 4.0, egui::Color32::from_rgb(255, 190, 70));
                            painter.rect_filled(
                                egui::Rect::from_center_size(
                                    egui::pos2(car_x + 4.0, car_y),
                                    egui::vec2(7.0, 8.0),
                                ),
                                2.0,
                                egui::Color32::from_rgb(40, 55, 75),
                            );
                        }

                    }
                }

                // Right-click to open the effect menu.
                let menu_response = ui.interact(rect, ui.id().with("effect_menu"), egui::Sense::click());

                // Show the context menu when right-clicked.
                menu_response.context_menu(|ui| {
                    let max_height = ui.ctx().screen_rect().height() * 0.8;

                    egui::ScrollArea::vertical()
                        .max_height(max_height)
                        .show(ui, |ui| {
                            ui.set_min_width(180.0);
                            ui.label("Visual effect");
                            ui.separator();

                            ui.selectable_value(&mut self.effect, Effect::Waveform, "Waveform");
                            ui.selectable_value(&mut self.effect, Effect::Bars, "Bars");
                            ui.selectable_value(&mut self.effect, Effect::Dots, "Dots");
                            ui.selectable_value(&mut self.effect, Effect::PeakCaps, "PeakCaps");
                            ui.selectable_value(&mut self.effect, Effect::MirroredBars, "Mirrored Bars");
                            ui.selectable_value(&mut self.effect, Effect::Blocks, "Blocks");
                            ui.selectable_value(&mut self.effect, Effect::GlowBars, "Glow Bars");
                            ui.selectable_value(&mut self.effect, Effect::BassPulse, "Bass Pulse");
                            ui.selectable_value(&mut self.effect, Effect::RadialSpectrum, "Radial Spectrum");
                            ui.selectable_value(&mut self.effect, Effect::FallingSparks, "Falling Sparks");
                            ui.selectable_value(&mut self.effect, Effect::Rain, "Rain");
                            ui.selectable_value(&mut self.effect, Effect::EqualizerCity, "Equalizer City");
                            ui.selectable_value(&mut self.effect, Effect::CometTrails, "Comet Trails");
                            ui.selectable_value(&mut self.effect, Effect::LiquidBlobs, "Liquid Blobs");
                            ui.selectable_value(&mut self.effect, Effect::StarfieldWarp, "Starfield Warp");
                            ui.selectable_value(&mut self.effect, Effect::Aurora, "Aurora");
                            ui.selectable_value(&mut self.effect, Effect::Rally, "Rally");

                            ui.separator();

                            ui.menu_button("Settings", |ui| {
                                if ui.button("Waveform colors…").clicked() {
                                    self.show_waveform_colors = true;
                                }
                            });

                            if self.show_waveform_colors {
                                egui::Modal::new(egui::Id::new("waveform_colors_modal")).show(ctx, |ui| {
                                    ui.heading("Waveform colors");

                                    ui.horizontal(|ui| {
                                        ui.label("Start");
                                        ui.color_edit_button_srgba(&mut self.waveform_start);
                                    });

                                    ui.horizontal(|ui| {
                                        ui.label("End");
                                        ui.color_edit_button_srgba(&mut self.waveform_end);
                                    });

                                    ui.separator();

                                    if ui.button("Close").clicked() {
                                        self.show_waveform_colors = false;
                                    }
                                });
                            }

                        });
                });

                // Drag the window using the top 24 pixels.
                let drag_rect = egui::Rect::from_min_size(
                    rect.min,
                    egui::vec2(rect.width(), 24.0),
                );
                
                // Handle dragging the window by interacting with the drag_rect.
                let drag_response = ui.interact(
                    drag_rect,
                    ui.id().with("window_drag"),
                    egui::Sense::drag(),
                );

                // If the drag has started, send a command to the viewport to start dragging the window.
                if drag_response.drag_started() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }

                // Put this button in the top-right corner.
                let close_rect = egui::Rect::from_min_size(
                    egui::pos2(rect.right() - 30.0, rect.top() + 2.0),
                    egui::vec2(26.0, 20.0),
                );

                // Draw the close button and handle its click event.
                let close_response = ui.interact(
                    close_rect,
                    ui.id().with("close_button"),
                    egui::Sense::click(),
                );

                // Check if the pointer is over the window, so we can show the close button when hovered.
                let pointer_over_window = ctx.input(|input| {
                    input.pointer
                        .hover_pos()
                        .is_some_and(|pos| rect.contains(pos))
                });

                // Draw the close button only when the pointer is over the window or the button itself is hovered.
                if pointer_over_window || close_response.hovered() {
                    let close_color = if close_response.hovered() {
                        egui::Color32::from_rgb(110, 45, 55)
                    } else {
                        egui::Color32::from_rgb(70, 35, 45)
                    };

                    painter.rect_filled(close_rect, 4.0, close_color);
                    painter.text(
                        close_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "×",
                        egui::FontId::proportional(16.0),
                        egui::Color32::WHITE,
                    );
                }

                if close_response.clicked() {
                    std::process::exit(0);
                }

                // Resize from the bottom-right corner.
                let handle_size = 18.0;
                let resize_rect = egui::Rect::from_min_size(
                    rect.right_bottom()
                        - egui::vec2(handle_size, handle_size),
                    egui::vec2(handle_size, handle_size),
                );

                // Draw a small triangle in the bottom-right corner to indicate resizing.
                let resize_response = ui.interact(
                    resize_rect,
                    ui.id().with("window_resize"),
                    egui::Sense::drag(),
                );

                // Draw a small triangle in the bottom-right corner to indicate resizing.
                if resize_response.drag_started() {
                    ctx.send_viewport_cmd(
                        egui::ViewportCommand::BeginResize(
                            egui::ResizeDirection::SouthEast,
                        ),
                    );
                }

                // Right-clicking the resize grip will close the application.
                if resize_response.secondary_clicked() {
                    //ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    std::process::exit(0);
                }

                // Title and resize grip.
                if pointer_over_window {
                    painter.text(
                        egui::pos2(rect.left() + 12.0, rect.top() + 6.0),
                        egui::Align2::LEFT_TOP,
                        "SYSTEM AUDIO",
                        egui::FontId::proportional(10.0),
                        egui::Color32::from_rgb(190, 205, 225),
                    );
                }

                if pointer_over_window {
                    painter.text(
                        rect.right_bottom() - egui::vec2(5.0, 3.0),
                        egui::Align2::RIGHT_BOTTOM,
                        "◢",
                        egui::FontId::proportional(13.0),
                        egui::Color32::from_gray(170),
                    );
                }
            });

            // Save the window position if it has changed.
            if let Some(outer_rect) = ctx.input(|input| input.viewport().outer_rect) {
                let pos = [
                    outer_rect.min.x.round() as i32,
                    outer_rect.min.y.round() as i32,
                ];

                if self.last_saved_position != Some(pos) {
                    let _ = fs::write(
                        position_file(),
                        format!("{} {}", pos[0], pos[1]),
                    );
                    self.last_saved_position = Some(pos);
                }
            }

        ctx.request_repaint_after(Duration::from_millis(FRAME_INTERVAL_MS));

    }

    // Make the window background fully transparent.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
    [0.0, 0.0, 0.0, 0.0]
    }
}

// Entry point for the application.
fn main() -> eframe::Result<()> {
    let saved_position = load_position();
    let levels = start_loopback();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GibbyVisualizer")
            .with_inner_size([740.0, 120.0])
            .with_decorations(false)
            .with_resizable(true)
            .with_transparent(true)
            .with_taskbar(false)     // Hide from taskbar/dock
            .with_window_level(egui::WindowLevel::AlwaysOnBottom)
            .with_position(saved_position.unwrap_or([0.0, 0.0])),
            persist_window: true,
        ..Default::default()
    };

    // Run the application.
    eframe::run_native(
        "GibbyVisualizer",
        options,
        Box::new(move |_cc| {
            let rain_drops = (0..BAND_COUNT * 3)
                .map(|i| {
                    let seed = i as u32;
                    let x = hash01(seed);

                    RainDrop {
                        x,
                        speed: 90.0 + hash01(seed.wrapping_add(10_000)) * 180.0,
                        y_offset: hash01(seed.wrapping_add(20_000)),
                        band: ((x * BAND_COUNT as f32) as usize).min(BAND_COUNT - 1),
                    }
                })
                .collect();
            let comets = (0..BAND_COUNT)
                .map(|i| {
                    let seed = i as u32;
                    Comet {
                        speed: 70.0 + hash01(seed + 1_000) * 140.0,
                        x_offset: hash01(seed + 2_000),
                        y: hash01(seed + 3_000),
                    }
                })
                .collect();
            let stars = (0..BAND_COUNT * 3)
                .map(|i| {
                    let seed = i as u32;
                    let angle = hash01(seed + 1_000) * std::f32::consts::TAU;
                    Star {
                        direction: egui::vec2(angle.cos(), angle.sin()),
                        start_radius: hash01(seed + 2_000),
                    }
                })
                .collect();
            
            // Create the application state and return it.
            Ok(Box::new(App {
                show_waveform_colors: false,
                waveform_start: egui::Color32::from_rgb(255, 198, 105),
                waveform_end: egui::Color32::from_rgb(105, 190, 255),
                levels,
                bands: [0.0; BAND_COUNT],
                peaks: [0.0; BAND_COUNT],
                previous_bands: [0.0; BAND_COUNT],
                sparks: Vec::new(),
                last_saved_position: saved_position.map(|p| [p[0] as i32, p[1] as i32]),
                effect: Effect::Waveform,
                rain_drops,
                comets,
                stars,
            }))
        }),
    )
}