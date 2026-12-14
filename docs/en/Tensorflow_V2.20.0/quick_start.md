# Quick Start

<!-- md-trans-meta sourceCommit=a1c1738b9157c94409c29ce317e8cea56c5e80ae translatedAt=2026-11-26T06:48:38.195Z pushedAt=2026-11-27T03:37:46.244Z -->

This document describes how to quickly install and call Kunpeng TensorFlow V2.20.0. It is intended for environment setup personnel who need to deploy TensorFlow on the Kunpeng platform.

## Installing Kunpeng TensorFlow

1. Obtain the Kunpeng TensorFlow patch repository.

   ```bash
   git clone -b master https://gitcode.com/boostkit/tensorflow.git kunpeng-tensorflow
   cd kunpeng-tensorflow
   ```

2. Obtain the official TensorFlow v2.20.0 baseline.

   ```bash
   git remote add tensorflow-upstream https://github.com/tensorflow/tensorflow.git
   git fetch tensorflow-upstream refs/tags/v2.20.0:refs/tags/v2.20.0
   ```

3. Create the complete TensorFlow source code with default features.

   ```bash
   python3 patches/Tensorflow_V2.20.0/prepare_source.py \
     --feature-set full-default \
     --output-dir ../tensorflow-full-default
   ```

   For usage instructions of other available combinations, see [Patch Release](../../../patches/Tensorflow_V2.20.0/README_en.md).

4. Select the required build target based on your actual use scenario. You do not need to build all targets at the same time. The following provides the reference commands for the pip build target.

   4.1. Configure Bazel.

      ```bash
      cd ../tensorflow-full-default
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

   4.2. Open `.tf_configure.bazelrc` and add the following build configurations before the line `build --action_env LD_LIBRARY_PATH=...`.

      ```bash
      build:cuda --repo_env TF_NEED_CUDA=1
      build:cuda --crosstool_top=@local_config_cuda//crosstool:toolchain
      build:cuda --@local_config_cuda//:enable_cuda
      build:cuda --config=cuda_version
      ```

   4.3. Build the TensorFlow pip package.

     ```bash
     bazel build \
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

   4.4. Install the TensorFlow pip package.

      ```bash
      pip install bazel-bin/tensorflow/tools/pip_package/wheel_house/tensorflow-2.20.0.dev0+selfbuilt-cp311-cp311-linux_aarch64.whl
      ```

5. Call TensorFlow interfaces.

   5.1. C++ interface call. The expected output is the system dynamic libraries that the TensorFlow C++ shared library depends on.

      ```bash
      ldd /usr/local/lib64/python3.11/site-packages/tensorflow/libtensorflow_cc.so.2
      ```

   5.2. Python interface call. The expected output is the TensorFlow lib path.

      ```bash
       cd ..
       python3 -c "import tensorflow; print(tensorflow.sysconfig.get_lib())"
      ```

If you encounter any problem during the compilation, see [TensorFlow Porting Guide](https://www.hikunpeng.com/document/detail/en/SRA/ecosystemEnable/TensorFlow/kunpengtensorflow_02_0001.html).

## Running the Inference Service

Kunpeng TensorFlow can serve as a TensorFlow dependency and be integrated into an inference service. The current version supports building an online inference service based on open-source TensorFlow Serving.

### TensorFlow Serving

Before use, TensorFlow Serving must be compiled based on the complete TensorFlow source code generated from this repository. For the complete procedure, see [Installation Guide](./installation_guide.md#building-tensorflow-serving).

#### Using KDNN Kernel Optimizations

KDNN (Kunpeng Deep Neural Network Library) is a high-performance AI operator library optimized for the Kunpeng platform. Its MatMul, FusedMatMul, and SparseMatMul operators have been adapted for TensorFlow. Integrating KDNN reduces the latency of neural network operators and improves model inference performance.

1. Start the server.

    ```bash
    numactl -N 0 /path/to/serving/bazel-bin/tensorflow_serving/model_servers/tensorflow_model_server --port=8889 --model_name=deepfm --model_base_path=/path/to/model_zoo/models/deepfm
    ```

    >![icon note](public_sys-resources/icon-note.gif) **NOTE:**
    >`numactl -N 0` means binding the program to run on NUMA node 0.

2. Start the client performance test.

    ```bash
    docker run -it --rm --cpuset-cpus="$(cat /sys/devices/system/node/node0/cpulist)" --cpuset-mems="0" --net host  nvcr.io/nvidia/tritonserver:24.05-py3-sdk perf_analyzer --concurrency-range 28:28:1 -p 8000 -f perf.csv -m deepfm --service-kind tfserving -i grpc --request-distribution poisson -b 128  -u localhost:8889 --percentile 99 --input-data=random
    ```

    >![icon note](public_sys-resources/icon-note.gif) **NOTE:**
    >`--cpuset-cpus`: Sets the CPU cores bound to the container.
    >`--cpuset-mems`: Sets the NUMA memory node bound to the container.

    After the performance test starts, if the server displays "KDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable \`TF\_ENABLE\_KDNN\_OPTS=0\`", it indicates that the feature is successfully enabled.

    KDNN is enabled by default. You can disable KDNN by setting the environment variable `TF_ENABLE_KDNN_OPTS=0`.

    The densification path of the SparseMatMul operator is enabled by default. You can disable it separately by setting the environment variable `TF_ENABLE_KDNN_SPARSE_MATMUL_TO_DENSE=0`. For details, see [API Reference](./api_reference.md).

    ![1 zh cn image 0000002504453619](figures/1_zh-cn_image_0000002504453619.png)

#### Using ANNC Static Graph Fusion

The Kunpeng TensorFlow ANNC static graph fusion feature provides environment variables that allow operators to be fused individually or all at once. This section provides usage examples only. For detailed instructions, see [API Reference](./api_reference.md).

1. Start the server.

    ```bash
    ANNC_FUSED_ALL=1 numactl -N 0 /path/to/serving/bazel-bin/tensorflow_serving/model_servers/tensorflow_model_server --port=8889 --model_name=deepfm --model_base_path=/path/to/model_zoo/models/deepfm
    ```

    >![icon note](public_sys-resources/icon-note.gif) **NOTE:**
    >`numactl -N 0` means binding the program to run on NUMA node 0.

2. Start the client performance test.

    ```bash
    docker run -it --rm --cpuset-cpus="$(cat /sys/devices/system/node/node0/cpulist)" --cpuset-mems="0" --net host  nvcr.io/nvidia/tritonserver:24.05-py3-sdk perf_analyzer --concurrency-range 28:28:1 -p 8000 -f perf.csv -m deepfm --service-kind tfserving -i grpc --request-distribution poisson -b 128  -u localhost:8889 --percentile 99 --input-data=random
    ```

    >![icon note](public_sys-resources/icon-note.gif) **NOTE:**
    >`--cpuset-cpus`: Sets the CPU cores bound to the container.
    >`--cpuset-mems`: Sets the NUMA memory node bound to the container.

This section provides usage examples only. The ANNC static graph fusion feature requires the model to contain specific subgraphs; if the model does not contain such subgraphs, the feature does not take effect. You can verify whether the ANNC static graph fusion feature is successfully integrated by running the benchmark tests with the examples.

## Change History

| Version | Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | This is the first official release.|
