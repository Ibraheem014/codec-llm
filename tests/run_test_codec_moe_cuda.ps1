$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PyExe    = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$VcBat    = Join-Path $RepoRoot "tools\vc.bat"
$SyncChk  = Join-Path $RepoRoot "tools\check_syncthreads.py"
$CuFile   = Join-Path $RepoRoot "llamacpp-src\ggml\src\ggml-cuda\codec_moe_cuda.cu"
$HdrDir   = Join-Path $RepoRoot "llamacpp-src\ggml\include"
$TestSrc  = Join-Path $PSScriptRoot "test_codec_moe_cuda.cpp"

if (-not (Test-Path $CuFile)) {
    throw "Missing codec_moe_cuda.cu at $CuFile"
}
if (-not (Test-Path (Join-Path $HdrDir "codec_moe_cuda.h"))) {
    throw "Missing codec_moe_cuda.h at $HdrDir"
}

Write-Host "=== 1. Static __syncthreads() divergence check ==="
& $PyExe $SyncChk --file $CuFile --all-kernels
if ($LASTEXITCODE -ne 0) {
    throw "check_syncthreads.py failed with exit code $LASTEXITCODE"
}

$OutDir = Join-Path $env:TEMP "codec_moe_cuda_test_build"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$TestExe = Join-Path $OutDir "test_codec_moe_cuda.exe"

$GgmlCudaLib = Join-Path $RepoRoot "llamacpp-src\build\ggml\src\ggml-cuda\ggml-cuda.lib"
$GgmlBinDir  = Join-Path $RepoRoot "llamacpp-src\build\bin"
$GgmlCudaDll = Join-Path $GgmlBinDir "ggml-cuda.dll"

if ((Test-Path $GgmlCudaLib) -and (Test-Path $GgmlCudaDll)) {
    Write-Host "=== 2. Building test_codec_moe_cuda.exe against built ggml-cuda.lib ==="
    $CudaInc = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\include"
    $CudaLib = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\lib\x64\cudart.lib"
    $ObjFile = Join-Path $OutDir "test_codec_moe_cuda.obj"
    $cmd = "`"$VcBat`" cl /nologo /EHsc /O2 /std:c++17 /D_CRT_SECURE_NO_WARNINGS /DGGML_BACKEND_SHARED /I`"$HdrDir`" /I`"$CudaInc`" /Fo`"$ObjFile`" `"$TestSrc`" /link `"$GgmlCudaLib`" `"$CudaLib`" /OUT:`"$TestExe`""
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) {
        throw "MSVC build failed with exit code $LASTEXITCODE"
    }
    $env:PATH = "$GgmlBinDir;$env:PATH"
} else {
    Write-Host "=== 2. Building standalone test_codec_moe_cuda.exe via nvcc (sm_120a) ==="
    $cmd = "`"$VcBat`" nvcc -std=c++17 -O2 -arch=sm_120a -Xcompiler /D_CRT_SECURE_NO_WARNINGS -I`"$HdrDir`" `"$CuFile`" `"$TestSrc`" -o `"$TestExe`""
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) {
        throw "nvcc build failed with exit code $LASTEXITCODE"
    }
}

Write-Host "=== 3. Running test_codec_moe_cuda.exe ==="
& $TestExe
if ($LASTEXITCODE -ne 0) {
    throw "test_codec_moe_cuda.exe failed with exit code $LASTEXITCODE"
}
Write-Host "=== test_codec_moe_cuda PASSED ==="
