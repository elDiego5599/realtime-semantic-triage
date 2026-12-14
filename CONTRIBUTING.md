# Contribution standards

## Demonstrate that it works

Before calling a task complete, provide a reproducible demonstration from an
input to an observable result. Record the exact command, the fixture or dataset,
the expected and actual result, and where the evidence is saved. Unit tests
verify individual rules; they do not replace an end-to-end demonstration.

For evaluation or performance claims, include the dataset and split, model and
configuration, hardware, measurement method, and relevant limitations. Keep
warnings and failures visible. Use a representative fixture when real data
cannot be shared or used reproducibly, and never commit private or raw data.
