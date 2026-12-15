use std::env;
use std::path::PathBuf;

fn main() 
{
    // CEC 2019 Benchmark Suite
    println!("cargo:rerun-if-changed=c_src/CEC2019 Benchmark Suite/cec19_func.cpp");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    let cec2019_path = manifest_dir
        .join("c_src")
        .join("CEC2019 Benchmark Suite")
        .join("cec19_func.cpp");


    println!("cargo:rerun-if-changed={}", cec2019_path.display());

    assert!
    (
        cec2019_path.exists(),
        "Could not find C++ benchmark file at: {:?}",
        cec2019_path
    );

    cc::Build::new()
        .cpp(true)
        .define("WINDOWS", None) // Replicates -DWINDOWS from the original instructions
        .file(cec2019_path)
        .warnings(false)
        .compile("cec19");
    // -------------------------------------------- //

    // CEC 2017 Benchmark Suite
    let cec2017_path = manifest_dir
        .join("c_src")
        .join("CEC2017 Benchmark Suite")
        .join("cec17_test_func.cpp");

    println!("cargo:rerun-if-changed={}", cec2017_path.display());

    assert!(
        cec2017_path.exists(),
        "Could not find CEC2017 C++ benchmark file at: {:?}",
        cec2017_path
    );

    cc::Build::new()
        .cpp(true)
        .define("WINDOWS", None)
        .file(cec2017_path)
        .warnings(false)
        .compile("cec17");

    // -------------------------------------------- //

    // CEC 2014 Benchmark Suite    
    let cec14_path = manifest_dir
        .join("c_src")
        .join("CEC2014 Benchmark Suite")
        .join("cec14_test_func.cpp");

    println!("cargo:rerun-if-changed={}", cec14_path.display());

    assert!(
        cec14_path.exists(),
        "Could not find CEC2014 C++ benchmark file at: {:?}",
        cec14_path
    );

    cc::Build::new()
        .cpp(true)
        .define("WINDOWS", None)
        .file(cec14_path)
        .warnings(false)
        .compile("cec14");
    // -------------------------------------------- //

    // CEC 2020 Benchmark Suite
    let cec20_path = manifest_dir
        .join("c_src")
        .join("CEC2020 Benchmark Suite")
        .join("cec20_test_func.cpp");

    println!("cargo:rerun-if-changed={}", cec20_path.display());

    assert!(
        cec20_path.exists(),
        "Could not find CEC2020 C++ benchmark file at: {:?}",
        cec20_path
    );

    cc::Build::new()
        .cpp(true)
        .define("WINDOWS", None)
        .file(cec20_path)
        .warnings(false)
        .compile("cec20");
    // -------------------------------------------- //

    // CEC 2021 Benchmark Suite
    let cec21_path = manifest_dir
        .join("c_src")
        .join("CEC2021 Benchmark Suite")
        .join("cec21_test_func.cpp");

    println!("cargo:rerun-if-changed={}", cec21_path.display());

    assert!(
        cec21_path.exists(),
        "Could not find CEC2021 C++ benchmark file at: {:?}",
        cec21_path
    );

    cc::Build::new()
        .cpp(true)
        .define("WINDOWS", None)
        .file(cec21_path)
        .warnings(false)
        .compile("cec21");
    // -------------------------------------------- //

}