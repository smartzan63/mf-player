//! Native throughput probe using captured real decoder RGBA frames and their original PTS.
use smoothframes::Interpolator;
use std::{fs, time::Instant};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(
        args.len(),
        8,
        "usage: realprobe PLUGINS RGBA PTS WIDTH HEIGHT SOURCE_FPS TARGET_FPS"
    );
    let (w, h) = (
        args[4].parse::<usize>().unwrap(),
        args[5].parse::<usize>().unwrap(),
    );
    let (src, target) = (
        args[6].parse::<f64>().unwrap(),
        args[7].parse::<f64>().unwrap(),
    );
    let data = fs::read(&args[2]).unwrap();
    let pts: Vec<i64> = fs::read_to_string(&args[3])
        .unwrap()
        .lines()
        .map(|v| v.parse().unwrap())
        .collect();
    assert!(pts.len() >= 6);
    assert_eq!(data.len(), pts.len() * w * h * 4);
    assert!(pts.windows(2).all(|p| p[1] > p[0]));
    let setup = Instant::now();
    let mut engine = Interpolator::new(&args[1], w, h, src, target).unwrap();
    println!("setup_seconds={:.6}", setup.elapsed().as_secs_f64());
    let mut output = vec![0u8; w * h * 4];
    let mut index = 0;
    let mut queued_s = 0.0;
    let mut rendered_s = 0.0;
    let start = Instant::now();
    for (frame, pts) in data.chunks_exact(w * h * 4).zip(pts.iter()) {
        let t = Instant::now();
        engine.queue(frame, *pts).unwrap();
        queued_s += t.elapsed().as_secs_f64();
        loop {
            let t = Instant::now();
            let ready = engine.render(index, &mut output).unwrap();
            rendered_s += t.elapsed().as_secs_f64();
            if !ready {
                break;
            }
            index += 1;
        }
    }
    engine.end();
    let expected = ((pts[pts.len() - 1] - pts[0]) as f64 * target / 1e6).floor() as i32 + 1;
    while index < expected {
        let t = Instant::now();
        assert!(engine.render(index, &mut output).unwrap());
        rendered_s += t.elapsed().as_secs_f64();
        index += 1;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let media_seconds = (pts[pts.len() - 1] - pts[0]) as f64 / 1e6 + 1.0 / src;
    assert_eq!(index, expected);
    assert!(output.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
    println!("native_real_frames width={w} height={h} source_fps={src} target_fps={target} inputs={} outputs={index} media_seconds={media_seconds:.6} elapsed_seconds={elapsed:.6} queue_seconds={queued_s:.6} render_seconds={rendered_s:.6} realtime_ratio={:.6}",pts.len(),media_seconds/elapsed);
    drop(engine);
    if elapsed > media_seconds {
        eprintln!("FAIL: native processing alone exceeds the source playback duration");
        std::process::exit(1);
    }
    println!(
        "PASS: native processing fits the source duration; decoder/GL/audio/display are excluded"
    );
}
