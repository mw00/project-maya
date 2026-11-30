# Limit Maya's Linux ROCm service to selected GPUs

On a host with an integrated GPU and discrete accelerators, use a systemd
device allowlist to limit Maya's ROCm service to the GPUs it uses. ROCm's
`ROCR_VISIBLE_DEVICES` controls which devices the application sees. The
KFD driver uses the service's render-node permissions when discovering
available devices.

## Start the service with an allowlist

Identify the render nodes for the physical GPUs you want to use, including
any helper or drafter. This example uses three PCI addresses. Substitute
your own addresses and your existing foreground launch command.

```bash
gpu_pci=(0000:03:00.0 0000:07:00.0 0000:0f:00.0)
device_args=(--property=DevicePolicy=closed --property='DeviceAllow=/dev/kfd rw')
for pci in "${gpu_pci[@]}"; do
    node=$(readlink -e "/dev/dri/by-path/pci-$pci-render") || exit 1
    test -c "$node" || exit 1
    device_args+=(--property="DeviceAllow=$node rw")
done

sudo systemd-run --unit=maya-rocm --collect \
    --uid="$(id -un)" --gid="$(id -gn)" --working-directory="$PWD" \
    "${device_args[@]}" -- /absolute/path/to/foreground-launcher
```

The service runs as your user and needs that user's usual access to the
GPU devices, model files and configuration. The allowlist belongs on the
service that starts the engine. For an existing system service, set the
same `DevicePolicy` and resolved `DeviceAllow` entries in a service drop-in.

Check the GPU PCI addresses and helper roles in Maya's startup log before
serving requests. Visible GPU indices can change under an allowlist. If
you also use `ROCR_VISIBLE_DEVICES`, prefer UUIDs in the desired order.
The display's GPU access is managed separately from the Maya service.

## What we measured

On a three-R9700 system with an integrated GPU, a matched DeepSeek V4.1
Flash Q4 XL replay used the same experimental AMDGPU build in both arms.
The device allowlist eliminated integrated-GPU page-table writes in
the trace, and all eight outputs and expert placement matched. The
longest inference queue pause was much shorter with the allowlist than
with the ROCr mask alone. Startup and teardown still had multi-second
pauses on the discrete GPUs. The comparison covers one replay per arm
on that driver.
