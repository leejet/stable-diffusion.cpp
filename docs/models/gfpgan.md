# GFPGAN

GFPGAN restores faces in an existing image. It runs through DGL only: RetinaFace
finds the faces and their landmarks, GFPGAN restores each aligned 512x512 crop,
and the result is blended back into the image. The image size does not change.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| Face restorer | [GFPGANv1.4.pth](https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth) | `load_upscaler` (DGL) | Required |
| Face detector | [detection_Resnet50_Final.pth](https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth) | `load_detector` (DGL) | Required; provides the landmarks for alignment |

## Usage

### DGL

| Example | Description |
| --- | --- |
| [Restore faces](../../dgl-templates/gfpgan/gfpgan-restore-faces.dgl) | Detect, restore and blend the faces of an image. |

#### Run a script

Edit paths and settings in the script's `var` block, then run from the
repository root. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\gfpgan\gfpgan-restore-faces.dgl
```

**Linux/macOS**

```sh
./build/bin/sd-cli -M dgl --script dgl-templates/gfpgan/gfpgan-restore-faces.dgl
```

Add `--check` to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

## Options

* `faces::detect`: `input_size` is the length of the short image side used for
  detection. The long side is limited to four times this value, so very elongated
  images are searched at a lower resolution. `select` keeps all faces, the one
  closest to the center, or the largest. `max_faces` limits `all` to the most
  confident faces.
* `faces::paste`: `opacity` mixes the restored face with the original. `feather`
  is the width of the soft border relative to the crop.

## Notes and limitations

* Only the clean GFPGAN architecture is supported (v1.2, v1.3, v1.4). RestoreFormer
  and the original v1 weights are not.
* The noise stored in the checkpoint is used instead of random noise, so results are
  reproducible.
* Grayscale images are accepted. The result is RGB if a face was restored.
* Every face is processed at 512x512. Larger faces lose detail; lower `opacity` to
  keep more of the original.
* The RetinaFace detector requires the ResNet-50 weights. It also works with
  `detections::detect`, for example in an [ADetailer](adetailer.md) script.
