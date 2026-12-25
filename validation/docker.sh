#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
for base in python:3.12-slim-bookworm ubuntu:24.04; do
  tag="engrax-validation-${base%%:*}"
  docker build -f validation/Dockerfile --build-arg BASE="$base" -t "$tag" .
  docker run --rm --network none "$tag"
done
