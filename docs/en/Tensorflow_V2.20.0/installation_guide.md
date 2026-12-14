# Installation Guide

<!-- md-trans-meta sourceCommit=e7a0fe3fb64a43f5fadc1652e65b805d8d31d3ce translatedAt=2026-11-26T06:48:38.195Z pushedAt=2026-11-27T03:37:46.244Z -->

This document describes the installation process of TensorFlow V2.20.0 on the Kunpeng platform, covering preparing the build environment, preparing the TensorFlow source code, building TensorFlow artifacts, verifying the features, and troubleshooting cases. It is intended for users who need to install and use TensorFlow on Kunpeng servers.

## Preparing the Build Environment

The build environment for the currently maintained version is as follows.

| Item | Version or Requirement |
| --- | --- |
| CPU | Kunpeng 950 processor |
| OS | openEuler 24.03 LTS SP3 |
| GCC/G++ | 12.3.1 |
| Bazel | 7.4.1 |
| Python | 3.11.x |
| CUDA  | 12.8.0 |
| cuDNN | 9.5.0 |

## Installing Basic Dependencies

Install the basic dependency packages.

   ```bash
   yum install -y gcc gcc-c++ git patch python3 python3-devel unzip
   ```

Among the currently maintained features, only the ANNC feature includes a GPU operator (FlashAttentionForward); other features (KDNN and KEmbedding) are pure CPU optimizations.

To use the ANNC GPU operator, install CUDA/cuDNN. For installation instructions, see section [CUDA Installation Guide](#cuda-installation-guide). The recommended CUDA installation path is `/usr/local/cuda-12.8`.

If you use only the ANNC KPFused CPU operators, the build is for CPU and CUDA does not need to be installed.

TensorFlow V2.20.0 is built using the officially specified Bazel 7.4.1. For Bazel installation instructions, see section [Install Bazel](https://www.hikunpeng.com/document/detail/en/SRA/ecosystemEnable/TensorFlow/kunpengtensorflow_02_0008.html) in the *TensorFlow Porting Guide*.

>![icon-note](public_sys-resources/icon-note.gif) **NOTE**
>
>CUDA/cuDNN is required only for GPU operators. For a pure CPU build, you can skip the "CUDA Installation Guide" section and proceed directly to "Preparing TensorFlow Source Code".

### CUDA Installation Guide

#### Checking Hardware and System

  1. Check whether any GPU exists.

     ```bash
     lspci | grep -i nvidia
     ```

     If there is any output, an NVIDIA GPU is present. The first line of the output contains GPU device information, similar to the following.

     ```output
     2a:00.0 VGA compatible controller: NVIDIA Corporation Device 2685 (rev a1)
     2a:00.1 Audio device: NVIDIA Corporation AD102 High Definition Audio Controller (rev a1)
     ```

  2. Install dependencies.

     ```bash
     yum install -y gcc make dkms
     yum install -y kernel-devel-$(uname -r) kernel-headers-$(uname -r)
     ```

  3. Visit the [NVIDIA CUDA GPU Compute Capability List](https://developer.nvidia.com/cuda-gpus) and look up your GPU model. If the model is found in the list, your GPU supports CUDA. If the output in step 1 does not show the GPU model (for example, Device 2685), run `lspci -nn | grep -i nvidia` to view device information including the model name.

#### Installing CUDA

  1. Disable the nouveau driver.
  
     Check whether the system has loaded the nouveau driver. If there is any output, the nouveau driver is enabled and needs to be disabled.

     ```bash
     lsmod | grep nouveau
     ```
  
  2. Download the CUDA toolkit.

     Official CUDA 12.8 download link: [CUDA Toolkit 12.8 Downloads](https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Linux&target_arch=arm64-sbsa&Compilation=Native&Distribution=RHEL&target_version=8)

     Download the CUDA toolkit for the corresponding version. Only the CUDA toolkit needs to be downloaded; there is no need to download the GPU driver separately. The CUDA toolkit `cuda_12.8.0_***_linux_sbsa.run` includes the GPU driver.

  3. Install the CUDA toolkit.

     Install the toolkit, grant executable permissions and run the .run file, then follow the prompts to complete the installation.

     ```bash
     ./cuda_12.8.0_***_linux_sbsa.run
     ```

     Add environment variables. After installation is complete, add the CUDA path to the system environment variables (the default installation path `/usr/local/cuda-12.8` is recommended).

  4. Verify the installation.
  
     Check the CUDA version. If CUDA 12.8.0-related information is output, the installation is successful.

     ```bash
     nvcc --version
     ```

## Preparing TensorFlow Source Code

### Selecting a Feature Combination

| Feature Combination | Contents | Corresponding Patches (in Application Order) | Applicable Scenario |
| --- | --- | --- | --- |
| common-only | Common build integration (common) and the gtest coverage test framework | patches/Tensorflow_V2.20.0/feature/0001-tensorflow_2.20.0-common.patch | Checks common changes without enabling acceleration features. |
| kdnn-core | Common build integration (common), KDNN kernel optimizations | patches/Tensorflow_V2.20.0/feature/0001-tensorflow_2.20.0-common.patch<br>patches/Tensorflow_V2.20.0/feature/0002-tensorflow_2.20.0-kdnn.patch | Uses KDNN kernel optimizations. |
| kdnn-annc | Common build integration (common), KDNN kernel optimizations, ANNC static graph fusion | patches/Tensorflow_V2.20.0/feature/0001-tensorflow_2.20.0-common.patch<br>patches/Tensorflow_V2.20.0/feature/0002-tensorflow_2.20.0-kdnn.patch<br>patches/Tensorflow_V2.20.0/feature/0003-tensorflow_2.20.0-annc.patch | Uses KDNN and ANNC static graph fusion. |
| full-default | Common build integration (common), KDNN kernel optimizations, ANNC static graph fusion, KEmbedding custom operators | patches/Tensorflow_V2.20.0/feature/0001-tensorflow_2.20.0-common.patch<br>patches/Tensorflow_V2.20.0/feature/0002-tensorflow_2.20.0-kdnn.patch<br>patches/Tensorflow_V2.20.0/feature/0003-tensorflow_2.20.0-annc.patch<br>patches/Tensorflow_V2.20.0/feature/0004-tensorflow_2.20.0-kembedding.patch | Uses all currently maintained features. |

### Generating Complete Source Code

1. Download the patch repository and obtain the official TensorFlow baseline.

   ```bash
   git clone -b master https://gitcode.com/boostkit/tensorflow.git kunpeng-tensorflow
   cd kunpeng-tensorflow
   git remote add tensorflow-upstream https://github.com/tensorflow/tensorflow.git
   git fetch tensorflow-upstream refs/tags/v2.20.0:refs/tags/v2.20.0
   ```

2. Create the complete TensorFlow source code as needed. Both CPU-only and GPU builds use the `full-default` combination and are distinguished at build time by whether CUDA is enabled.

   ```bash
   # Create the complete TensorFlow source code with all features (for both CPU-only and GPU builds)
   python3 patches/Tensorflow_V2.20.0/prepare_source.py \
     --feature-set full-default \
     --output-dir ../tensorflow-full-default
   ```

   For other combinations, simply modify `--feature-set`. The output directory contains the complete source code of the official TensorFlow `v2.20.0` and the selected patches.

## Preparing Feature Dependencies

### KDNN

`kdnn-core`, `kdnn-annc`, and `full-default` all require the KDNN header files and static libraries.

#### Downloading the KDNN Package and Checksum File

Go to the [KDNN releases page](https://gitcode.com/boostkit/boostsra/releases), locate release v1.5.0, and download the following files:

- KDNN package: `BoostKit-boostcore-kdnn_3.3.0.zip`
- SHA256 checksum file: `BoostKit-boostcore-kdnn_3.3.0.zip.sha256sum`

#### Verifying Package Integrity

##### Overview

To check whether the software package is incomplete due to network or device issues during transmission or storage, verify the integrity of the software package after obtaining it. Only a software package that passes verification can be deployed.<br>
Here, we determine whether the software package is complete by comparing the checksum recorded in the checksum file with the checksum calculated manually. If the two values match, the package is intact. Otherwise, download the package again.

##### Prerequisites

Prepare the following files before verifying package integrity.

- Package: `BoostKit-boostcore-kdnn_xxx.zip`
- Checksum file: a `.sha256sum` file with the same name as the package

##### Procedure

To verify package integrity, perform the following steps.

1. Calculate the SHA256 checksum of the package.

   - On Linux, run the following command:

      ```bash
      sha256sum BoostKit-boostcore-kdnn_xxx.zip
      ```

   - On Windows, run the following command:

      ```bash
      certutil -hashfile BoostKit-boostcore-kdnn_xxx.zip SHA256
      ```

   After the command is executed, the checksum is displayed.
2. Compare the checksum calculated in step 1 with the SHA256 value in the checksum file.<br>
   If they match, the package is intact. Otherwise, download the package again.

#### Installing the KDNN Software Package

1. Decompress the KDNN software package and install it using the `rpm -ivh` command.

   ```bash
   unzip BoostKit-boostcore-kdnn_3.3.0.zip
   rpm -ivh boostcore-kdnn-3.3.0-1.aarch64.rpm
   ```

   After installation, the header files are located at `/usr/local/kdnn/include`, and the thread pool and OpenMP libraries are located at `/usr/local/kdnn/lib/threadpool` and `/usr/local/kdnn/lib/omp`, respectively.
   TensorFlow integration uses the thread pool version.

2. Place the KDNN header files and the thread pool static library into the generated TensorFlow source code.

   ```bash
    export TF_PATH=/path/to/tensorflow
    mkdir -p $TF_PATH/third_party/KDNN/src
    cp -r /usr/local/kdnn/include $TF_PATH/third_party/KDNN/
    cp /usr/local/kdnn/lib/threadpool/libkdnn.a \
     $TF_PATH/third_party/KDNN/src/
   ```

3. Apply the KDNN header file adaptation patch.

   ```bash
   cd $TF_PATH/third_party/KDNN
   patch -p0 < tensorflow_kdnn_include_adapter.patch
   ```

### ANNC Static Graph Fusion

The ANNC static graph fusion code is already included in the `kdnn-annc` and `full-default` feature combinations, so there is no need to download it again or apply the TensorFlow patch.

> ![icon-note](public_sys-resources/icon-note.gif) **NOTE**
>
> The ANNC feature includes GPU operators. To build a version with GPU operators, prepare the CUDA/cuDNN environment as described in section [Building the GPU Version](#building-the-gpu-version); a GPU environment is not required if you use only CPU fusion operators.

KDNN dependency preparation should be completed before building.

### KEmbedding

1. The KEmbedding code is already included in the `full-default` feature combination, and no additional source code download is required.

   ```bash
   cd /path/to/tensorflow
   bazel build //third_party/kembedding:kembedding_embedding_table_lookup.so
   ```

   >![icon-note](public_sys-resources/icon-note.gif) **NOTE**
   >
   >If only the KEmbedding dynamic library is needed, you can build it separately in the generated TensorFlow source code. If you need to build the complete TensorFlow artifacts, skip this step.

2. The build artifact is `bazel-bin/third_party/kembedding/kembedding_embedding_table_lookup.so`.

## Building TensorFlow Artifacts

If you do not use the inference service, you can also build the desired TensorFlow targets directly in the generated source code as needed.

>![icon-note](public_sys-resources/icon-note.gif) **Build option:**
>
>`--define=enable_kdnn=true` enables KDNN kernel optimizations. Add this option when using the `kdnn-core`, `kdnn-annc`, or `full-default` feature combination. The `common-only` combination does not include KDNN code and does not require this option. The build examples below assume that KDNN is enabled.

### Building the TensorFlow pip Package

1. Configure Bazel.

   ```bash
   cd /path/to/tensorflow
   ./configure
   You have bazel 7.4.1 installed.
   Please specify the location of python. [Default is /usr/bin/python3]: 


   Found possible Python library paths:
   /usr/lib/python3.11/site-packages
   /usr/lib64/python3.11/site-packages
   /usr/local/lib/python3.11/site-packages
   /usr/local/lib64/python3.11/site-packages
   Please input the desired Python library path to use.  Default is [/usr/lib/python3.11/site-packages]

   Do you wish to build TensorFlow with ROCm support? [y/N]: n
   No ROCm support will be enabled for TensorFlow.

   Do you wish to build TensorFlow with CUDA support? [y/N]: n
   No CUDA support will be enabled for TensorFlow.

   Do you want to use Clang to build TensorFlow? [Y/n]: n
   GCC will be used to compile TensorFlow.

   Please specify optimization flags to use during compilation when bazel option "--config=opt" is specified [Default is -Wno-sign-compare]: 


   Would you like to interactively configure ./WORKSPACE for Android builds? [y/N]: n
   Not configuring the WORKSPACE for Android builds.

   Preconfigured Bazel build configs. You can use any of the below by adding "--config=<>" to your build command. See .bazelrc for more details.
         --config=mkl            # Build with MKL support.
         --config=mkl_aarch64    # Build with oneDNN and Compute Library for the Arm Architecture (ACL).
         --config=monolithic     # Config for mostly static monolithic build.
         --config=numa           # Build with NUMA support.
         --config=dynamic_kernels        # (Experimental) Build kernels into separate shared objects.
         --config=v1             # Build with TensorFlow 1 API instead of TF 2 API.
   Preconfigured Bazel build configs to DISABLE default on features:
         --config=nogcp          # Disable GCP support.
         --config=nonccl         # Disable NVIDIA NCCL support.
   Configuration finished
   ```

2. Build the TensorFlow pip package.

   ```bash
   cd /path/to/tensorflow
   bazel build \
   --experimental_repo_remote_exec \
   --cxxopt=-std=c++17 \
   --host_cxxopt=-std=c++17 \
   --copt=-march=armv8.5-a \
   --host_copt=-march=armv8.5-a \
   --check_direct_dependencies=off \
   -c opt \
   --define=enable_kdnn=true \
   --linkopt=-Wl,--stub-group-size=0x2000000 \
   //tensorflow/tools/pip_package:wheel
   ```

3. After the build is complete, check the artifacts directory.

   ```bash
   ls bazel-bin/tensorflow/tools/pip_package/wheel_house/
   ```

   If the output is similar to the following, the pip package is built successfully.

   ```output
   tensorflow-2.20.0.dev0+selfbuilt-cp311-cp311-linux_aarch64.whl
   ```

### Installing the TensorFlow pip Package

```bash
pip install bazel-bin/tensorflow/tools/pip_package/wheel_house/tensorflow-2.20.0.dev0+selfbuilt-cp311-cp311-linux_aarch64.whl
```

### Building the GPU Version

>![icon-note](public_sys-resources/icon-note.gif) **NOTE**
>
>To build TensorFlow with support for ANNC GPU operators, compile TensorFlow with GPU support.

The `kdnn-annc` and `full-default` feature combinations include GPU operators for ANNC static graph fusion. The GPU operator implementation depends on CUDA, so the GPU version must be built. The `common-only` and `kdnn-core` combinations do not include GPU operators and can be built according to the CPU version build procedure described in the [Building the TensorFlow pip Package](#building-the-tensorflow-pip-package) section above.

#### Environment Requirements

In addition to the basic dependencies in [Preparing the Build Environment](#preparing-the-build-environment), the GPU version has the following environment requirements.

| Item | Version |
| --- | --- |
| CUDA | 12.8.0 |
| cuDNN | 9.5.0 |

The recommended CUDA installation path is `/usr/local/cuda-12.8`.

1. Install CUDA.

   1. Check the hardware and system: check whether any GPU exists and install dependencies.

      ```bash
      lspci | grep -i nvidia
      yum install -y gcc make dkms
      yum install -y kernel-devel-$(uname -r) kernel-headers-$(uname -r)
      ```

      If there is any output, an NVIDIA GPU is present. The first line of the output contains GPU device information, similar to the following.

      ```output
      2a:00.0 VGA compatible controller: NVIDIA Corporation Device 2685 (rev a1)
      2a:00.1 Audio device: NVIDIA Corporation AD102 High Definition Audio Controller (rev a1)
      ```

      Visit the [NVIDIA CUDA GPU Compute Capability List](https://developer.nvidia.com/cuda-gpus) and look up your GPU model. If the model is found in the list, your GPU supports CUDA.

   2. Disable the nouveau driver.

      Check whether the system has loaded the nouveau driver. If there is any output, the nouveau driver is enabled and needs to be disabled.

      ```bash
      lsmod | grep nouveau
      ```

   3. Download the CUDA toolkit.

      Official CUDA 12.8 download link: [CUDA Toolkit 12.8 Downloads](https://developer.nvidia.com/cuda-12-8-0-download-archive?target_os=Linux&target_arch=arm64-sbsa&Compilation=Native&Distribution=RHEL&target_version=8)

      Download the CUDA toolkit for the corresponding version. Only the CUDA toolkit needs to be downloaded; there is no need to download the GPU driver separately. The CUDA toolkit `cuda_12.8.0_***_linux_sbsa.run` includes the GPU driver.

   4. Install the CUDA toolkit.

      Install the toolkit, grant executable permissions and run the .run file, then follow the prompts to complete the installation.

      ```bash
      ./cuda_12.8.0_***_linux_sbsa.run
      ```

      Add environment variables. After installation is complete, add the CUDA path to the system environment variables (the default installation path `/usr/local/cuda-12.8` is recommended).

   5. Verify the installation.

      Check the CUDA version. If CUDA 12.8.0-related information is output, the installation is successful.

      ```bash
      nvcc --version
      ```

#### Configuring Bazel

1. Enable CUDA support.

   ```bash
   cd /path/to/tensorflow
   ./configure
   ```

   In the interactive configuration screen, select `y` for `Do you wish to build TensorFlow with CUDA support? [y/N]`, and complete the subsequent CUDA parameter configurations as prompted. For options that do not show `N` or `n`, press `[Enter]` to confirm. The key configuration items are as follows.

   ```bash
   Do you wish to build TensorFlow with ROCm support? [y/N]: n
   No ROCm support will be enabled for TensorFlow.

   Do you wish to build TensorFlow with CUDA support? [y/N]: y
   CUDA support will be enabled for TensorFlow.

   Please specify the hermetic CUDA version you want to use or leave empty to use the default version. 12.8.0


   Please specify the hermetic cuDNN version you want to use or leave empty to use the default version. 9.5.0


   Please specify a list of comma-separated CUDA compute capabilities you want to build with.
   You can find the compute capability of your device at: https://developer.nvidia.com/cuda-gpus. Each capability can be specified as "x.y" or "compute_xy" to include both virtual and binary GPU code, or as "sm_xy" to only include the binary code.
   Please note that each additional compute capability significantly increases your build time and binary size, and that TensorFlow only supports compute capabilities >= 3.5 [Default is: 3.5,7.0]: 8.9 


   Please specify the local CUDA path you want to use or leave empty to use the default version. 


   Please specify the local CUDNN path you want to use or leave empty to use the default version. 


   Please specify the local NCCL path you want to use or leave empty to use the default version. 


   Do you want to use clang as CUDA compiler? [Y/n]: n
   nvcc will be used as CUDA compiler.

   Please specify which gcc should be used by nvcc as the host compiler. [Default is /usr/bin/gcc]: 
   ```

2. Open `.tf_configure.bazelrc` and add the following build configurations before the line `build --action_env LD_LIBRARY_PATH=...`.

   ```bash
   build:cuda --repo_env TF_NEED_CUDA=1
   build:cuda --crosstool_top=@local_config_cuda//crosstool:toolchain
   build:cuda --@local_config_cuda//:enable_cuda
   build:cuda --config=cuda_version
   ```

#### Building the GPU Version pip Package

```bash
cd /path/to/tensorflow
bazel --output_base="$PWD/output" build \
  --distdir="$PWD/distdir" \
  --experimental_repo_remote_exec \
  --verbose_failures \
  --config=cuda --config=cuda_nvcc --config=cuda_wheel \
  --cxxopt=-std=c++17 --host_cxxopt=-std=c++17 \
  --copt=-march=armv8.5-a --linkopt=-fuse-ld=gold \
  --config=opt \
  --define=enable_kdnn=true \
  --linkopt=-Wl,--stub-group-size=0x2000000 \
  --action_env=CLANG_CUDA=0 \
  --repo_env=CLANG_CUDA=0 \
  --repo_env=PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
  --repo_env=PIP_TRUSTED_HOST=mirrors.aliyun.com \
  --@local_config_cuda//cuda:override_include_cuda_libs=true \
  --repo_env=CC=/usr/bin/gcc \
  --repo_env=CXX=/usr/bin/g++ \
  --repo_env=CUDA_PATH=/usr/local/cuda-12.8 \
  //tensorflow/tools/pip_package:wheel
```

The installation method is the same as that in [Installing the TensorFlow pip Package](#installing-the-tensorflow-pip-package).

## Verifying Features

>![icon-note](public_sys-resources/icon-note.gif) **NOTE**
>
>You should complete building and installing the TensorFlow pip package before verifying the features. Do not run verification commands in the TensorFlow source root directory; otherwise, Python will preferentially load the `tensorflow/` package in the source directory instead of the installed pip package, causing an import error.

### ANNC Static Graph Fusion

#### CPU Operator Verification

After entering the test directory, run the test commands.

```bash
cd tensorflow/python/grappler/embedding_fused_test
python main.py --list
python main.py --op {op_name}
```

ANNC CPU operator static graph fusion takes effect only for subgraphs that meet specific structural and input constraints.

#### GPU Operator Verification

After entering the test directory, run the test commands.

```bash
cd tensorflow/python/grappler/flash_attn_opt_test
python main.py --list
python main.py --op {op_name}
```

ANNC GPU operator (FlashAttentionForward) static graph fusion takes effect only for subgraphs that meet specific structural and input constraints and requires CUDA environment support.

### KDNN

1. Enter the test directory and query the supported modules.

   ```bash
   cd /path/to/tensorflow/tensorflow/python/kernel_tests/benchmark
   python main.py --list
   ```

2. Select an operator from the query results and run the test.

   ```bash
   python main.py --op {op_name} --performance_test True
   ```

   After the command completes, the output is similar to the following (each test case outputs the functional and performance test results in sequence).

   ```output
   Function testing: batch_matmul_2D_fp32_bcFalse_taTrue_tbTrue ...
   Functional test passed
   Performance testing: MatMul_2D_79_1570_256_False_False ...
   Testing: MatMul_2D_79_1570_256_False_False ...
   ✅ Profile saved to: bench_logs/plugins/profile/MatMul_2D_79_1570_256_False_False_kdnn_0
   Testing: MatMul_2D_79_1570_256_False_False ...
   ✅ Profile saved to: bench_logs/plugins/profile/MatMul_2D_79_1570_256_False_False_kdnn_1
   Performance test passed; performance improved by 187.43%; elapsed time with KDNN enabled: 150.41 us; elapsed time with KDNN disabled: 432.33 us
   ```

   If the output contains "Functional test passed" and "Performance test passed", the execution has passed and the corresponding operator integration is successful.

### KEmbedding

After entering the test directory, run the test commands.

```bash
cd /path/to/tensorflow
bazel test //third_party/kembedding:embedding_table_lookup_op_test \
  --test_output=errors
bazel run //third_party/kembedding:embedding_table_lookup_benchmark
```

## (Optional) Building the Inference Service

The current version supports building an inference service based on open-source TensorFlow Serving.

### Building TensorFlow Serving

Prepare the TensorFlow Serving source code, Bazel, and build dependencies according to [Compiling TensorFlow Serving](https://www.hikunpeng.com/document/detail/en/SRA/perfEval/benchmarksra/kunpengmodelzoo_06_0011.html) in the *Inference Performance Benchmark Testing for Search and Recommendation Ranking Models*.

1. At compile time, point `--tensorflow_dir` to the complete TensorFlow source code generated following this guide.

   ```bash
   cd /path/to/serving
   sh compile_serving.sh \
     --tensorflow_dir /path/to/tensorflow \
     --features gcc12
   ```

2. Check the build artifacts.

   ```output
   /path/to/serving/bazel-bin/tensorflow_serving/model_servers/tensorflow_model_server
   ```

TensorFlow Serving is integrated through the local TensorFlow source code. When changing the feature combination, you do not need to reorganize the Serving source code. Instead, regenerate the corresponding TensorFlow source code, prepare its dependencies, and rebuild Serving.

## Troubleshooting Cases

When compiling TensorFlow, refer to the following troubleshooting case.

### Missing libnvrtc-builtins.so.12.5

**Symptom**

After TensorFlow is compiled and installed, running `python import tensorflow` reports an error, prompting "libnvrtc-builtins.so.12.5: cannot open shared object file: No such file or directory". The detailed information is as follows.

```bash
Traceback (most recent call last):
File "<string>", line 1, in <module>
File "/usr/local/lib64/python3.11/site-packages/tensorflow/__init__.py", line 40, in <module>
from tensorflow.python import pywrap_tensorflow as _pywrap_tensorflow # pylint: disable=unused-import
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
File "/usr/local/lib64/python3.11/site-packages/tensorflow/python/pywrap_tensorflow.py", line 37, in <module>
self_check.preload_check()
File "/usr/local/lib64/python3.11/site-packages/tensorflow/python/platform/self_check.py", line 63, in preload_check
from tensorflow.python.platform import _pywrap_cpu_feature_guard
ImportError: libnvrtc-builtins.so.12.5: cannot open shared object file: No such file or directory
```

**Key Process and Root Cause Analysis**

The TensorFlow build script hardcodes `libnvrtc-builtins.so.12.5` as the dependency version, but the actually installed version is CUDA 12.8, whose corresponding library file is `libnvrtc-builtins.so.12.8`. At runtime, the dynamic linker cannot find the library of the expected version, causing the import to fail.

**Conclusion, Solution, and Effect**

NVIDIA guarantees binary backward compatibility of the nvrtc-builtins library within the same major CUDA version (12.x). Creating a version symlink directly allows normal operation without affecting functionality or performance.

1. Run the following command to fix the issue.

    ```bash
    cd /usr/local/cuda-12.8/lib64
    ln -sf libnvrtc-builtins.so.12.8 libnvrtc-builtins.so.12.5
    ldconfig
    ```

2. Verify the fix.

    ```bash
    python3 -c "import tensorflow; print(tensorflow.sysconfig.get_lib())"
    ```

After running the above commands, no error is reported, and the TensorFlow system path can be output normally.

## Change History

| Version | Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | This is the first official release. |
