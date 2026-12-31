param(
    [Parameter(Mandatory)][string]$Prefix,
    [ValidateSet('cpu', 'cuda', 'vulkan')][string]$Backend = 'cpu',
    [string]$CudaArchitecture = "89"
)
$ErrorActionPreference = 'Stop'

function Invoke-BuildCommand([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

$prefixPath = [IO.Path]::GetFullPath($Prefix)
$work = "$prefixPath.work"
$source = Join-Path $work 'source'
$build = Join-Path $work 'build'
if (Test-Path $work) { throw "Choose a fresh SDK prefix. $work already exists." }
New-Item -ItemType Directory -Path $work | Out-Null

$edgeRevision = 'fb064ff05cab769707c11741e11fb69226635b39'
$ggmlRevision = 'f270346d688c7bec7c56bae2ae73343aba6817ad'
Invoke-BuildCommand git @('init', '-q', $source)
Invoke-BuildCommand git @('-C', $source, 'fetch', '-q', '--depth=1', 'https://github.com/THU-MIG/edge-dit.cpp.git', $edgeRevision)
Invoke-BuildCommand git @('-C', $source, 'checkout', '-q', '--detach', 'FETCH_HEAD')
Invoke-BuildCommand git @('-C', $source, 'submodule', 'update', '--init', '--depth=1', 'third_party/ggml')
if ((git -C "$source/third_party/ggml" rev-parse HEAD) -ne $ggmlRevision) { throw 'Unexpected GGML revision' }
$patches = @('edge_wan_sdk.patch', 'edge_ltx_sdk.patch', 'edge_ltx_av_timestep_scale.patch', 'edge_ltx_audio_stft_channels.patch', 'edge_wan_stage_weights.patch',
    'edge_loader_chunked.patch', 'edge_wan_stage_vae.patch', 'edge_wan_stage_all_bind.patch',
    'edge_loader_f16_pieces.patch', 'edge_umt5_real_prefix.patch', 'edge_ltx_start_image.patch',
    'edge_wan_prompt_clean.patch', 'edge_ltx_tokenizer_thread.patch')
if ($Backend -eq 'cpu') {
    $patches += @('edge_wan_cpu_attention.patch', 'edge_wan_context_cut.patch')
}
Copy-Item (Join-Path $PSScriptRoot 'edge_wan_unipc.hpp') (Join-Path $source 'src/dit_models/components/scheduler/wan_unipc.hpp')  # Wan's solver
$patches += 'edge_wan_unipc.patch'
Copy-Item (Join-Path $PSScriptRoot 'edge_wan_prompt_clean.hpp') (Join-Path $source 'src/dit_models/components/text_encoders/wan_prompt_clean.hpp')  # for its patch
foreach ($patch in $patches) {
    Invoke-BuildCommand git @('-C', $source, 'apply', (Join-Path $PSScriptRoot $patch))
}
Invoke-BuildCommand git @('-C', $source, 'apply', (Join-Path $PSScriptRoot 'edge_wan_preview.patch'))
Invoke-BuildCommand git @('-C', $source, 'apply', (Join-Path $PSScriptRoot 'edge_ltx_preview.patch'))
Invoke-BuildCommand git @('-C', $source, 'apply', (Join-Path $PSScriptRoot 'edge_first_step.patch'))
if ($Backend -eq 'cpu') {
    Invoke-BuildCommand git @('-C', "$source/third_party/ggml", 'apply',
        (Join-Path $PSScriptRoot 'edge_ltx_cpu_im2col.patch'))
} elseif ($Backend -eq 'cuda') {
    Invoke-BuildCommand git @('-C', "$source/third_party/ggml", 'apply',
        (Join-Path $PSScriptRoot 'edge_ggml_cuda_reduce_race.patch'),
        # Flash attention adds V*softmax in FP16: 13% off at 32k keys (long video) without this.
        (Join-Path $PSScriptRoot 'edge_ggml_cuda_flash_f32_sums.patch'),
        # A graph the GPU could not run (out of memory) fails its own request, and the next one runs.
        (Join-Path $PSScriptRoot 'ggml_cuda_report_failure.patch'))
}

$compatibility = Join-Path $PSScriptRoot 'edge_wan_msvc_compat.h'
$msvcOptions = Join-Path $work 'msvc-options.cmake'
@'
add_compile_options(
  "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/EHsc>"
  "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/FI${MM_EDGE_MSVC_HEADER}>"
  "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/DNOMINMAX>")
'@ | Set-Content -Path $msvcOptions -Encoding Ascii
$configure = @('-S', $source, '-B', $build, '-G', 'Visual Studio 17 2022', '-A', 'x64',
    '-DGGML_NATIVE=OFF', '-DGGML_OPENMP=OFF', '-DBUILD_SHARED_LIBS=OFF',
    '-DED_BUILD_SHARED_LIBS=ON', '-DED_BUILD_EXAMPLES=OFF', '-DED_ENABLE_CUDNN_SDPA=OFF',
    "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=$msvcOptions", "-DMM_EDGE_MSVC_HEADER=$compatibility")
if ($Backend -eq 'cuda') {
    $configure += @('-DED_GGML_CUDA=ON', "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchitecture")
} elseif ($Backend -eq 'vulkan') {
    $configure += '-DED_GGML_VULKAN=ON'
}
Invoke-BuildCommand cmake $configure
Invoke-BuildCommand cmake @('--build', $build, '--config', 'Release', '--parallel', '2', '--target', 'edgedit')

foreach ($dir in 'include', 'bin', 'lib', 'share/licenses/edge-dit', 'share/licenses/ggml') {
    New-Item -ItemType Directory -Force -Path "$prefixPath/$dir" | Out-Null
}
Copy-Item "$source/include/edge-dit.h" "$prefixPath/include/"
Copy-Item (Get-ChildItem $build -Recurse -Filter edgedit.dll | Select-Object -First 1).FullName "$prefixPath/bin/"
Copy-Item (Get-ChildItem $build -Recurse -Filter edgedit.lib | Select-Object -First 1).FullName "$prefixPath/lib/"
Copy-Item "$source/LICENSE", "$source/THIRD_PARTY_NOTICES.md" "$prefixPath/share/licenses/edge-dit/"
if (Test-Path "$source/NOTICE") { Copy-Item "$source/NOTICE" "$prefixPath/share/licenses/edge-dit/" }
Copy-Item "$source/third_party/ggml/LICENSE" "$prefixPath/share/licenses/ggml/"
