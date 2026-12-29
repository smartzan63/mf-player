//! End-to-end native contract check, independent of Android GL/UI scheduling.
use smoothframes::Interpolator;
fn center(bytes: &[u8], w: usize, h: usize) -> f64 {
    let mut sum = 0.0;
    let mut weight = 0.0;
    for y in 0..h {
        for x in 0..w {
            let v = bytes[(y * w + x) * 4];
            if v > 128 {
                sum += x as f64 * (v - 128) as f64;
                weight += (v - 128) as f64;
            }
        }
    }
    sum / weight
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 2 {
        panic!("usage: frameprobe PLUGIN_DIRECTORY [TARGET_FPS]");
    }
    if std::env::var_os("SMOOTH_EARLY_DROP").is_some() {
        for target in [60.0, 120.0] {
            for attempt in 0..3 {
                let mut engine = Interpolator::new(&args[1], 640, 360, 24.0, target).unwrap();
                let input = vec![128u8; 640 * 360 * 4];
                for n in 0..8 {
                    engine
                        .queue(&input, (n as f64 / 24.0 * 1_000_000.0).round() as i64)
                        .unwrap();
                }
                let mut output = vec![0; input.len()];
                assert!(engine.render(0, &mut output).unwrap());
                // Remaining prefetched requests/frames must be joined/freed during an early flush.
                drop(engine);
                println!("PASS early_drop target={target} iteration={attempt}");
            }
        }
        return;
    }
    let target = args.get(2).map_or(60.0, |v| v.parse::<f64>().unwrap());
    let (w, h) = (
        args.get(3).map_or(640, |v| v.parse().unwrap()),
        args.get(4).map_or(360, |v| v.parse().unwrap()),
    );
    let mut engine = Interpolator::new(&args[1], w, h, 24.0, target).unwrap();
    let mut input = vec![0u8; w * h * 4];
    let mut output = vec![0u8; w * h * 4];
    let mut index = 0;
    let mut centers = Vec::new();
    let mut queue_seconds = 0.0;
    let mut render_seconds = 0.0;
    let start = std::time::Instant::now();
    for n in 0..24 {
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 4;
                let v = if x >= 30 + n * 4 && x < 110 + n * 4 && (80..160).contains(&y) {
                    210
                } else {
                    32
                };
                input[p..p + 3].fill(v);
                input[p + 3] = 255;
            }
        }
        let queue_start = std::time::Instant::now();
        engine
            .queue(&input, (n as f64 / 24.0 * 1_000_000.0).round() as i64)
            .unwrap();
        queue_seconds += queue_start.elapsed().as_secs_f64();
        loop {
            let render_start = std::time::Instant::now();
            let ready = engine.render(index, &mut output).unwrap();
            render_seconds += render_start.elapsed().as_secs_f64();
            if !ready {
                break;
            }
            let x = center(&output, w, h);
            if index < 12 {
                println!("output={index} center_x={x:.4}");
            }
            centers.push(x);
            index += 1;
        }
    }
    engine.end();
    let expected = (23.0 / 24.0 * target).floor() as i32 + 1;
    while index < expected {
        let render_start = std::time::Instant::now();
        assert!(engine.render(index, &mut output).unwrap());
        render_seconds += render_start.elapsed().as_secs_f64();
        centers.push(center(&output, w, h));
        index += 1;
    }
    assert_eq!(
        index, expected,
        "EOS must drain exactly the real input timestamp range"
    );
    assert!(
        (centers[0] - 69.5).abs() < 0.1,
        "first output must preserve source position"
    );
    assert!(
        centers[1] > 69.6 && centers[1] < 73.4,
        "first intermediate position must lie between real source frames"
    );
    for pair in centers.windows(2) {
        assert!(pair[1] >= pair[0] - 0.2, "temporal motion must advance");
    }
    println!("PASS synthetic_contract dimensions={w}x{h} target={target} inputs=24 outputs={index} elapsed_seconds={:.6} native_queue_seconds={queue_seconds:.6} native_render_seconds={render_seconds:.6} checks=owned-buffer,generated-motion,monotonic-motion,eos-drain",start.elapsed().as_secs_f64());
}
