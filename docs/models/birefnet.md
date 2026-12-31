# BiRefNet Lite background removal

Removes the background of a picture with [ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite)
(MIT). The result is a PNG of the same size with the background transparent. It runs on Linux (x86-64 and ARM64) and
Windows CPUs, NVIDIA GPUs on x86-64 Linux and Windows, AMD GPUs on x86-64 Linux, Apple silicon Macs (CPU or Metal),
[Android phones](../hardware/android.md) and [iPhones](../hardware/iphone.md).

## Run it

```sh
multimodal pull birefnet-lite
multimodal serve
```

```sh
multimodal run birefnet-lite photo.jpg -o cutout.png
```

```sh
curl -fsS http://127.0.0.1:8000/v1/images/edits \
  -F model=birefnet-lite -F image=@photo.jpg \
  | jq -er '.data[0].b64_json' | base64 -d > cutout.png
```

Send one PNG or JPEG picture of at most 64 megapixels. `multimodal run` takes a file of up to 25 MiB. Over HTTP and on
the page [a request holds about 18 MiB](../server.md#post-v1imagesedits). The colours are kept as they are, and
transparency the picture already had is replaced.

On the page, press **Remove background** under a picture on **Images**, or add your own with **Remove a background**.
Then press **Generate**. Choosing BiRefNet Lite as the model does the same.

## Mask only

For the grayscale mask in place of the cut-out picture:

```sh
multimodal run birefnet-lite photo.jpg --set mask_only=true -o mask.png
```

Over HTTP, add `-F mask_only=true`, or `"mask_only":true` beside a base64 `image` in a JSON body.

## Precisions

`f32` is the default on CPUs, Macs and iPhones and `f16` on NVIDIA and AMD GPUs.
