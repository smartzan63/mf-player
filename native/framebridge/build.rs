//! Compiles the shared motion shaders (`src/shaders.rs`) to SPIR-V at build
//! time, so there is no shader compiler at runtime. The translation is text
//! only and keeps the shader math unchanged. Sampler bindings, the output
//! binding and the push-constant block (std430, 36 bytes) must match
//! `SAMPLERS`/`OUTPUT_BINDING` and the push layout in `src/vulkan.rs`.
//! Shared-work variants (`WORKGROUP_DEFINE`, `COOPERATIVE_DEFINE`) never
//! return before a barrier, so every invocation reaches it.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
mod shaders {
    include!("src/shaders.rs");
}

/// Combined-sampler bindings 0..SAMPLERS; the storage output follows them.
const SAMPLERS: usize = 8;
const OUTPUT_BINDING: usize = SAMPLERS;

fn compile_qnn(out: &Path) {
    for name in ["QNN_SDK_INCLUDE", "SMOOTH_QNN_CC", "SMOOTH_QNN_AR"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let enabled = env::var_os("CARGO_FEATURE_QNN").is_some();
    let source = if enabled {
        "src/qnn_session.c"
    } else {
        "src/qnn_unavailable.c"
    };
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-changed=src/qnn_session.h");
    let object = out.join("qnn_session_abi.o");
    let archive = out.join("libsmooth_qnn_abi.a");
    let mut compiler = Command::new(env::var_os("SMOOTH_QNN_CC").unwrap_or_else(|| "clang".into()));
    compiler.args(["-std=c11", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror"]);
    if enabled {
        let include = PathBuf::from(env::var_os("QNN_SDK_INCLUDE").expect("qnn feature requires QNN_SDK_INCLUDE pointing to QAIRT include/QNN; SDK headers are not vendored"));
        assert!(
            include.join("QnnInterface.h").is_file(),
            "QNN_SDK_INCLUDE does not contain QnnInterface.h"
        );
        compiler.arg("-I").arg(include);
    }
    let result = compiler
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .output()
        .expect("start QNN ABI C compiler");
    assert!(
        result.status.success(),
        "QNN ABI compile failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result = Command::new(env::var_os("SMOOTH_QNN_AR").unwrap_or_else(|| "llvm-ar".into()))
        .arg("crs")
        .arg(&archive)
        .arg(&object)
        .output()
        .expect("start QNN ABI archiver");
    assert!(
        result.status.success(),
        "QNN ABI archive failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=smooth_qnn_abi");
    println!("cargo:rustc-link-lib=dl");
}

fn compile_neon(out: &Path) {
    if env::var("TARGET").as_deref() != Ok("aarch64-linux-android") {
        return;
    }
    println!("cargo:rerun-if-changed=src/neon_motion.c");
    let obj = out.join("neon_motion.o");
    let status = Command::new(env::var_os("SMOOTH_QNN_CC").unwrap_or_else(|| "clang".into()))
        .args([
            "-std=c11",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-fvisibility=hidden",
            "-c",
            "src/neon_motion.c",
            "-o",
        ])
        .arg(&obj)
        .status()
        .expect("start Android C compiler");
    assert!(status.success(), "NEON compile failed: {status}");
    let status = Command::new(env::var_os("SMOOTH_QNN_AR").unwrap_or_else(|| "llvm-ar".into()))
        .arg("crs")
        .arg(out.join("libmf_neon.a"))
        .arg(obj)
        .status()
        .expect("start Android archiver");
    assert!(status.success(), "NEON archive failed: {status}");
    println!("cargo:rustc-link-lib=static=mf_neon");
}

fn neon_fit_shader() -> String {
    // A close second can beat the integer winner after texture filtering.
    // Keep the original search there. Always score the winner with Vulkan.
    let src = shaders::FLOW_SHADER;
    let start = src.find("    // Integer window around").unwrap();
    let end = src.find("    // END fine scores").unwrap();
    // The last two bytes hold the gap in hundredths. Four SAD units
    // across a 4x4 patch is an empirical guard, not a sampler guarantee.
    // Startup still checks both complete fields against the GPU.
    let choose = r#"    vec4 packedScore = floor(texelFetch(u_prev, ivec2(pc), 0) * 255.0 + 0.5);
    if (dot(packedScore.zw, vec2(1.0, 256.0)) <= 400.0) {
"#;
    let single = r#"    } else {
        gBest = packedScore.xy - 4.0;
        gRaw = 0.0;
        // Match the reference lattice's accumulation order, including
        // its separate zero-displacement candidate.
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
            gRaw += abs(lumTgt(pc + gBest + vec2(float(x) - 1.5, float(y) - 1.5)) - refv[y * 4 + x]);
        }
        if (all(equal(gBest, vec2(0.0)))) gRaw = min(gRaw, sadAt(pc));
        gCost = gRaw + penalty(pc, gBest, vec2(0.0), 1.0);
    }
"#;
    [&src[..start], choose, &src[start..end], single, &src[end..]].concat()
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shaders.rs");
    println!("cargo:rerun-if-env-changed=GLSLANG_VALIDATOR");

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    compile_qnn(&out);
    compile_neon(&out);
    let compiler = env::var_os("GLSLANG_VALIDATOR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("glslangValidator"));

    // Both coarse search variants are emitted; the engine selects one at
    // pipeline creation from the requested quality.
    let npu = |defines: &str| format!("{defines}{}", shaders::NPU_DEFINE);
    let blend = shaders::NPU_BLEND_DEFINES;
    // Reduced motion search uses the warp of a 1/8-resolution mid
    // field, the same text with the quarter-resolution factors replaced; the
    // default `warp` is unchanged.
    let warp_eighth = {
        let body = shaders::WARP_SHADER;
        assert_eq!(
            body.matches("candidate.xy * 4.0").count(),
            1,
            "warp_eighth: vector scale"
        );
        assert_eq!(
            body.matches(" * 0.25, vec2(0.5), u_qsize").count(),
            2,
            "warp_eighth: mid lookups"
        );
        assert_eq!(
            body.matches("4.0").count() + body.matches("0.25").count(),
            3,
            "warp_eighth: other factors"
        );
        body.replace("candidate.xy * 4.0", "candidate.xy * 8.0")
            .replace(
                " * 0.25, vec2(0.5), u_qsize",
                " * 0.125, vec2(0.5), u_qsize",
            )
    };
    let mali = fine_shader(false);
    let adreno = fine_shader(true);
    let fit = neon_fit_shader();
    let programs: [(&str, String, &str); 29] = [
        ("neon_fit", shaders::COARSE_DEFINES.into(), &fit),
        ("luma", String::new(), shaders::LUMA_SHADER),
        ("down", String::new(), shaders::DOWN_SHADER),
        (
            "coarse",
            shaders::COARSE_DEFINES.into(),
            shaders::FLOW_SHADER,
        ),
        (
            "coarse_wide",
            shaders::COARSE_WIDE_DEFINES.into(),
            shaders::FLOW_SHADER,
        ),
        (
            "fine",
            shaders::FINE_MEDIAN_DEFINES.into(),
            shaders::FLOW_SHADER,
        ),
        ("fine_g76", shaders::FINE_MEDIAN_DEFINES.into(), &mali),
        ("fine_840", shaders::FINE_MEDIAN_DEFINES.into(), &adreno),
        ("cut", shaders::WORKGROUP_DEFINE.into(), shaders::CUT_SHADER),
        ("mid", String::new(), shaders::MID_SHADER),
        (
            "warp",
            format!(
                "{}{}",
                shaders::WARP_FALLBACK_DEFINES,
                shaders::MID_SHARED_DEFINES
            ),
            shaders::WARP_SHADER,
        ),
        (
            "warp_eighth",
            format!(
                "{}{}",
                shaders::WARP_FALLBACK_DEFINES,
                shaders::MID_SHARED_DEFINES
            ),
            &warp_eighth,
        ),
        ("flow_median", String::new(), shaders::FLOW_MEDIAN_SHADER),
        ("npu_resize", String::new(), shaders::NPU_RESIZE_SHADER),
        ("npu_warp", String::new(), shaders::NPU_WARP_SHADER),
        ("npu_seed", String::new(), shaders::NPU_SEED_SHADER),
        (
            "coarse_npu",
            format!(
                "{}{}",
                npu(shaders::COARSE_DEFINES),
                shaders::SEED_LATTICE_DEFINE
            ),
            shaders::FLOW_SHADER,
        ),
        (
            "coarse_wide_npu",
            format!(
                "{}{}",
                npu(shaders::COARSE_WIDE_DEFINES),
                shaders::SEED_LATTICE_DEFINE
            ),
            shaders::FLOW_SHADER,
        ),
        (
            "fine_npu",
            npu(shaders::FINE_MEDIAN_DEFINES),
            shaders::FLOW_SHADER,
        ),
        (
            "fine_cut_points",
            format!(
                "{}{}",
                shaders::FINE_MEDIAN_DEFINES,
                shaders::CUT_POINTS_DEFINE
            ),
            shaders::FLOW_SHADER,
        ),
        ("npu_blend", blend.into(), shaders::NPU_WARP_SHADER),
        (
            "npu_blend_debug",
            format!("{blend}{}", shaders::NPU_BLEND_DEBUG_DEFINE),
            shaders::NPU_WARP_SHADER,
        ),
        (
            "npu_blend_b",
            format!("{blend}{}", shaders::NPU_BLEND_B_DEFINE),
            shaders::NPU_WARP_SHADER,
        ),
        (
            "npu_blend_b_debug",
            format!(
                "{blend}{}{}",
                shaders::NPU_BLEND_B_DEFINE,
                shaders::NPU_BLEND_DEBUG_DEFINE
            ),
            shaders::NPU_WARP_SHADER,
        ),
        (
            "npu_fb_conf",
            format!("{blend}{}", shaders::CONF_SHARED_DEFINES),
            shaders::NPU_FB_CONF_SHADER,
        ),
        (
            "npu_fb_conf_seedchk",
            format!(
                "{blend}{}{}",
                shaders::NPU_SEEDCHK_DEFINES,
                shaders::CONF_SHARED_DEFINES
            ),
            shaders::NPU_FB_CONF_SHADER,
        ),
        ("npu_flag_tile", blend.into(), shaders::NPU_FLAG_TILE_SHADER),
        (
            "npu_flag_sum",
            format!("{blend}{}", shaders::WORKGROUP_DEFINE),
            shaders::NPU_FLAG_SUM_SHADER,
        ),
        ("npu_region", blend.into(), shaders::NPU_REGION_SHADER),
    ];
    let raw = [
        ("ycbcr", shaders::YCBCR_SHADER.to_owned()),
        ("ycbcr_hdr", shaders::YCBCR_HDR_SHADER.to_owned()),
        ("present", shaders::PRESENT_SHADER.to_owned()),
        ("npu_pack", shaders::NPU_PACK_SHADER.to_owned()),
        ("npu_unpack", shaders::NPU_UNPACK_SHADER.to_owned()),
    ]
    .into_iter()
    // HDR output: derived from `ycbcr_hdr`, see `hdr_output_sources`.
    .chain(shaders::hdr_output_sources());
    let generated = programs
        .into_iter()
        .map(|(name, defines, body)| (name, compute_source(name, &defines, body)));
    for (name, source) in generated.chain(raw) {
        let comp = out.join(format!("{name}.comp"));
        let spv = out.join(format!("{name}.spv"));
        fs::write(&comp, source).unwrap_or_else(|e| panic!("write {}: {e}", comp.display()));
        let output = Command::new(&compiler)
            .arg("-V")
            .arg("--target-env")
            .arg("vulkan1.1")
            .arg("-S")
            .arg("comp")
            .arg("-o")
            .arg(&spv)
            .arg(&comp)
            .output()
            .unwrap_or_else(|e| panic!("cannot run {} for shader {name}: {e}", compiler.display()));
        if !output.status.success() {
            panic!(
                "glslangValidator failed for shader {name} ({}):\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        let bytes = fs::read(&spv).unwrap_or_else(|e| panic!("read {}: {e}", spv.display()));
        assert!(
            bytes.len() >= 20 && bytes.len() % 4 == 0 && bytes[..4] == 0x0723_0203u32.to_le_bytes(),
            "shader {name}: {} is not little-endian SPIR-V",
            spv.display()
        );
    }
}

/// Specialize only the standard Vulkan fine pass. Keep the 25 candidates,
/// 16 additions per score and strict tie order of FLOW_SHADER.
fn fine_shader(rolling: bool) -> String {
    use std::fmt::Write;
    fn replace(body: &mut String, section: &str, code: &str) {
        let begin = format!("// BEGIN fine {section}");
        let end = format!("// END fine {section}");
        assert_eq!(body.matches(&begin).count(), 1, "{begin}");
        assert_eq!(body.matches(&end).count(), 1, "{end}");
        body.replace_range(body.find(&begin).unwrap()..body.find(&end).unwrap(), code);
    }

    assert_eq!(shaders::FINE_RADIUS, 2);
    assert!(shaders::FINE_MEDIAN_DEFINES.contains("#define RADIUS 2\n"));
    let mut body = shaders::FLOW_SHADER.to_owned();
    let mut code = String::new();
    // G76 keeps the original lattice. Adreno 840 loads each row just
    // before its first use, so only four rows need to stay live.
    for row in 0..8 {
        if rolling {
            for x in 0..8 {
                let (dx, dy) = (x as f32 - 3.5, row as f32 - 3.5);
                writeln!(code, "float c{x}{row}=lumTgt(pc+base+vec2({dx},{dy}));").unwrap();
            }
        }
        if row < 3 {
            continue;
        }
        let j = row - 3;
        for i in 0..5 {
            code.push('{');
            if !rolling {
                writeln!(code, "const int j={j}; const int i={i};").unwrap();
            }
            code.push_str("float s=0.0;\n");
            for y in 0..4 {
                for x in 0..4 {
                    let cell = if rolling {
                        format!("c{}{}", i + x, j + y)
                    } else {
                        format!("cells[(j+{y})*CELLS+i+{x}]")
                    };
                    writeln!(code, "s+=abs({cell}-refv[{}]);", y * 4 + x).unwrap();
                }
            }
            if rolling {
                writeln!(code, "vec2 v=base+vec2({}.0,{}.0);", i - 2, j - 2).unwrap();
            } else {
                code.push_str("vec2 v=base+vec2(float(i-RADIUS),float(j-RADIUS));\n");
            }
            code.push_str("consider(v,s,s+penalty(pc,v,pred,1.0));}\n");
        }
    }
    replace(&mut body, "scores", &code);
    if !rolling {
        return body;
    }
    replace(&mut body, "lattice", "");

    // Only neighbours share the same penalty weight and SAD evaluation.
    code.clear();
    for (i, (x, y)) in [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().enumerate() {
        writeln!(code, "vec2 n{i}=coarseAt(cp+vec2({x}.0,{y}.0));").unwrap();
        if i > 0 {
            let tests: Vec<_> = (0..i).map(|k| format!("n{i} != n{k}")).collect();
            writeln!(code, "if ({})", tests.join(" && ")).unwrap();
        }
        writeln!(
            code,
            "{{float sn=sadAt(pc+n{i});consider(n{i},sn,sn+penalty(pc,n{i},pred,0.25));}}"
        )
        .unwrap();
    }
    replace(&mut body, "neighbours", &code);

    // The four shifted patches overlap. Reuse 32 filtered samples, retaining
    // sadAt's column sums and dot product and the original centre score.
    code.clear();
    for y in 0..6 {
        for x in 0..6 {
            if (x == 0 || x == 5) && (y == 0 || y == 5) {
                continue;
            }
            let (dx, dy) = (x as f32 - 2.5, y as f32 - 2.5);
            writeln!(code, "float v{x}{y}=lumTgt(pc+best+vec2({dx},{dy}));").unwrap();
        }
    }
    for (name, x, y) in [("sl", 0, 1), ("sr", 2, 1), ("sd", 1, 0), ("su", 1, 2)] {
        let rows: Vec<_> = (0..4)
            .map(|j| {
                let cells: Vec<_> = (0..4).map(|i| format!("v{}{}", x + i, y + j)).collect();
                format!("abs(vec4({})-R{j})", cells.join(","))
            })
            .collect();
        writeln!(code, "float {name}=dot({},vec4(1.0));", rows.join("+")).unwrap();
    }
    replace(&mut body, "fit", &code);
    body
}

/// GLSL ES 1.00 fragment body -> GLSL 450 compute source (see module docs).
fn compute_source(name: &str, defines: &str, body: &str) -> String {
    let mut samplers = Vec::new();
    let mut vectors = Vec::new();
    let mut scalars = Vec::new();
    let mut code = String::new();
    // Open conditional blocks, true for an `#ifdef NPU` / `#ifdef BLEND` /
    // `#ifdef SEEDCHK` the variant does not define or an `#ifndef BLEND` it
    // does; their uniforms are dropped (with the line).
    let has_npu = defines.contains("#define NPU");
    let has_blend = defines.contains("#define BLEND ");
    let has_seedchk = defines.contains("#define SEEDCHK ");
    let mut blocks: Vec<bool> = Vec::new();
    for line in format!("{}{}", shaders::HEADER, body).lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("precision ") {
            continue;
        }
        if trimmed.starts_with("#if") {
            blocks.push(
                (trimmed == "#ifdef NPU" && !has_npu)
                    || (trimmed == "#ifdef BLEND" && !has_blend)
                    || (trimmed == "#ifdef SEEDCHK" && !has_seedchk)
                    || (trimmed == "#ifndef BLEND" && has_blend),
            );
        } else if trimmed.starts_with("#endif") {
            blocks.pop();
        }
        if let Some(declaration) = trimmed.strip_prefix("uniform ") {
            if blocks.iter().any(|&hidden| hidden) {
                continue;
            }
            let declaration = declaration.trim_end_matches(';').trim();
            let (kind, ident) = declaration
                .split_once(' ')
                .unwrap_or_else(|| panic!("shader {name}: cannot parse uniform {trimmed:?}"));
            let ident = ident.trim().to_owned();
            match kind {
                "sampler2D" => samplers.push(ident),
                "vec2" => vectors.push(ident),
                "float" => scalars.push(ident),
                _ => panic!("shader {name}: unsupported uniform type in {trimmed:?}"),
            }
            continue;
        }
        let line = line
            .replace("gl_FragCoord", "fragCoord")
            .replace("gl_FragColor", "fragOut")
            .replace("void main()", "void fragmentMain()");
        code.push_str(&line);
        code.push('\n');
    }
    assert!(
        samplers.len() <= SAMPLERS,
        "shader {name}: more than {SAMPLERS} samplers"
    );
    assert!(
        vectors.len() <= 4,
        "shader {name}: more than 4 vec2 uniforms"
    );
    assert!(
        scalars.len() <= 1,
        "shader {name}: more than 1 float uniform"
    );
    assert!(
        code.contains("void fragmentMain()"),
        "shader {name}: no main()"
    );

    let mut s = String::from("#version 450\n");
    s.push_str(defines);
    s.push_str("layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n");
    for (binding, ident) in samplers.iter().enumerate() {
        s.push_str(&format!(
            "layout(set = 0, binding = {binding}) uniform sampler2D {ident};\n"
        ));
    }
    s.push_str(&format!(
        "layout(set = 0, binding = {OUTPUT_BINDING}, rgba8) uniform writeonly image2D fragTarget;\n"
    ));
    s.push_str(
        "layout(push_constant, std430) uniform Push { vec2 v0; vec2 v1; vec2 v2; vec2 v3; float f0; } smoothPushConstants;\n",
    );
    for (slot, ident) in vectors.iter().enumerate() {
        s.push_str(&format!("#define {ident} smoothPushConstants.v{slot}\n"));
    }
    for ident in &scalars {
        s.push_str(&format!("#define {ident} smoothPushConstants.f0\n"));
    }
    s.push_str("#define texture2D(s, p) textureLod(s, p, 0.0)\n");
    s.push_str("vec4 fragCoord;\nvec4 fragOut;\n");
    s.push_str(&code);
    if defines.contains(shaders::WORKGROUP_DEFINE) {
        s.push_str(
            r#"
void main() {
    fragCoord = vec4(vec2(gl_GlobalInvocationID.xy) + 0.5, 0.5, 1.0);
    fragOut = vec4(0.0);
    fragmentMain();
    if (gl_LocalInvocationIndex == 0u) {
        imageStore(fragTarget, ivec2(0), fragOut);
    }
}
"#,
        );
        return s;
    }
    if defines.contains(shaders::CUT_POINTS_DEFINE) {
        // Dispatched as 64 x 68 invocations: rows 0..63 are the scene-cut
        // test's 64x64 grid, rows 64..67 its 16x16 grid (`gridPoint`), with
        // CUT_SHADER's expressions on the same level size (`u_size`).
        s.push_str(
            r#"
float cutGrid(float i, float size, float n) {
    return floor((i + 0.5) * size / n);
}
bool onGrid64(float t, float size) {
    float i0 = floor(t * 64.0 / size);
    for (int d = -1; d <= 1; d++) {
        float i = i0 + float(d);
        if (i >= 0.0 && i < 64.0 && cutGrid(i, size, 64.0) == t) {
            return true;
        }
    }
    return false;
}
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    vec2 p;
    // Each texel is written by one invocation only: on small levels several grid points map to one
    // texel, so the lowest 64-grid index owns it, then the lowest 16-grid index.
    if (id.y < 64) {
        p = floor((vec2(float(id.x), float(id.y)) + 0.5) * u_size / 64.0) + 0.5;
        if ((id.x > 0 && cutGrid(float(id.x - 1), u_size.x, 64.0) == p.x - 0.5)
                || (id.y > 0 && cutGrid(float(id.y - 1), u_size.y, 64.0) == p.y - 0.5)) {
            return;
        }
    } else {
        int k = (id.y - 64) * 64 + id.x;
        if (k >= 256) {
            return;
        }
        int i = k % 16;
        int j = k / 16;
        p = floor((vec2(float(i), float(j)) + 0.5) * u_size / float(16)) + 0.5;
        if ((i > 0 && cutGrid(float(i - 1), u_size.x, float(16)) == p.x - 0.5)
                || (j > 0 && cutGrid(float(j - 1), u_size.y, float(16)) == p.y - 0.5)
                || (onGrid64(p.x - 0.5, u_size.x) && onGrid64(p.y - 0.5, u_size.y))) {
            return;
        }
    }
    fragCoord = vec4(p, 0.5, 1.0);
    fragOut = vec4(0.0);
    fragmentMain();
    imageStore(fragTarget, ivec2(p), fragOut);
}
"#,
        );
        return s;
    }
    if defines.contains(shaders::COOPERATIVE_DEFINE) {
        s.push_str(
            r#"
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    ivec2 extent = imageSize(fragTarget);
    fragCoord = vec4(vec2(id) + 0.5, 0.5, 1.0);
    fragOut = vec4(0.0);
    fragmentMain();
    if (id.x < extent.x && id.y < extent.y) {
        imageStore(fragTarget, id, fragOut);
    }
}
"#,
        );
        return s;
    }
    s.push_str(
        r#"
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    ivec2 extent = imageSize(fragTarget);
    if (id.x >= extent.x || id.y >= extent.y) {
        return;
    }
    fragCoord = vec4(vec2(id) + 0.5, 0.5, 1.0);
    fragOut = vec4(0.0);
    fragmentMain();
    imageStore(fragTarget, id, fragOut);
}
"#,
    );
    s
}
