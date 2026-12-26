# sea-g2p C ABI artifacts

Drop the two files the onnx build links against into this directory:

- `libsea_g2p_rs.so` (the Rust core shared library)
- `sea_g2p.h` (the C header declaring the six ABI functions)

The Dockerfile copies this directory into the builder and the runtime stage.
The `sea_g2p.bin` dictionary is not here; it lives in the mounted `/models`
directory next to the ONNX graph.