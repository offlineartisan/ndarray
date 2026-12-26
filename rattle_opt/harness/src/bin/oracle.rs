use ndarray::Array1;
use std::env;

fn gen_f64_pair(n: usize, seed: u64, mode: u32) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed ^ 0x9e3779b97f4a7c15u64;
    let mut next_u64 = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y) = match mode {
            0 => {
                // Uniform [-1, 1]
                let a = (next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0;
                let b = (next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0;
                (a, b)
            }
            1 => {
                // Alternating large/small cancellation
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let a = sign * (1e6 + (i as f64) * 0.125);
                let b = (1.0 + ((i % 17) as f64) * 0.03125) * if i % 3 == 0 { -1.0 } else { 1.0 };
                (a, b)
            }
            2 => {
                // Small exact dyadic integers / fractions (tests exactness)
                let a = ((i as i64 % 19) - 9) as f64 * 0.25;
                let b = (((i * 7) as i64 % 23) - 11) as f64 * 0.125;
                (a, b)
            }
            _ => {
                // Wide dynamic range (finite)
                let exp = ((next_u64() % 20) as i32) - 10;
                let scale = 2.0f64.powi(exp);
                let a = ((next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0) * scale;
                let b = ((next_u64() as f64 / u64::MAX as f64) * 2.0 - 1.0) * scale;
                (a, b)
            }
        };
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

fn gen_f32_pair(n: usize, seed: u64, mode: u32) -> (Vec<f32>, Vec<f32>) {
    let (xs64, ys64) = gen_f64_pair(n, seed, mode);
    let xs = xs64.into_iter().map(|v| v as f32).collect();
    let ys = ys64.into_iter().map(|v| v as f32).collect();
    (xs, ys)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dump_inputs = args.iter().any(|a| a == "--dump-jsonl");

    let lengths = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95,
        127, 128, 129, 255, 256, 257, 1000, 1024, 4096,
    ];

    for &n in &lengths {
        for mode in 0u32..4 {
            let (xs, ys) = gen_f64_pair(n, 0x1234_5678 + (n as u64) * 31 + mode as u64, mode);
            let a = Array1::from_vec(xs.clone());
            let b = Array1::from_vec(ys.clone());
            let r = a.dot(&b);
            if dump_inputs {
                let xhex: Vec<String> = xs.iter().map(|v| format!("{:016x}", v.to_bits())).collect();
                let yhex: Vec<String> = ys.iter().map(|v| format!("{:016x}", v.to_bits())).collect();
                println!(
                    "{{\"ty\":\"f64\",\"n\":{},\"mode\":{},\"out\":\"{:016x}\",\"xs\":[{}],\"ys\":[{}]}}",
                    n,
                    mode,
                    r.to_bits(),
                    xhex.iter().map(|s| format!("\"{}\"", s)).collect::<Vec<_>>().join(","),
                    yhex.iter().map(|s| format!("\"{}\"", s)).collect::<Vec<_>>().join(",")
                );
            } else {
                println!("f64 n={:4} mode={} bits={:016x} val={:.17e}", n, mode, r.to_bits(), r);
            }
        }
    }

    for &n in &lengths {
        for mode in 0u32..4 {
            let (xs, ys) = gen_f32_pair(n, 0x8765_4321 + (n as u64) * 37 + mode as u64, mode);
            let a = Array1::from_vec(xs.clone());
            let b = Array1::from_vec(ys.clone());
            let r = a.dot(&b);
            if dump_inputs {
                let xhex: Vec<String> = xs.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                let yhex: Vec<String> = ys.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
                println!(
                    "{{\"ty\":\"f32\",\"n\":{},\"mode\":{},\"out\":\"{:08x}\",\"xs\":[{}],\"ys\":[{}]}}",
                    n,
                    mode,
                    r.to_bits(),
                    xhex.iter().map(|s| format!("\"{}\"", s)).collect::<Vec<_>>().join(","),
                    yhex.iter().map(|s| format!("\"{}\"", s)).collect::<Vec<_>>().join(",")
                );
            } else {
                println!("f32 n={:4} mode={} bits={:08x} val={:.9e}", n, mode, r.to_bits(), r);
            }
        }
    }

    // Edge cases: NaN, +Inf, -Inf, negative zero
    if !dump_inputs {
        let nan_x = Array1::from_vec(vec![1.0f64; 35]);
        let mut nan_y = vec![2.0f64; 35];
        nan_y[19] = f64::NAN;
        let nan_y = Array1::from_vec(nan_y);
        println!("edge_f64_nan is_nan={}", nan_x.dot(&nan_y).is_nan());

        let inf_x = Array1::from_vec(vec![1.0f64; 35]);
        let mut inf_y = vec![2.0f64; 35];
        inf_y[34] = f64::INFINITY;
        let inf_y = Array1::from_vec(inf_y);
        println!("edge_f64_inf is_inf={} sign_pos={}", inf_x.dot(&inf_y).is_infinite(), inf_x.dot(&inf_y).is_sign_positive());

        let nan32_x = Array1::from_vec(vec![1.0f32; 67]);
        let mut nan32_y = vec![2.0f32; 67];
        nan32_y[65] = f32::NAN;
        let nan32_y = Array1::from_vec(nan32_y);
        println!("edge_f32_nan is_nan={}", nan32_x.dot(&nan32_y).is_nan());
    }
}
