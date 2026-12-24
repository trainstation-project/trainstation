IMAGE := ghcr.io/trainstation-project/trainstation
# the ROCm of the rocm extra's torch (pyproject.toml)
ROCM := rocm7.2
DATE := $(shell date +%Y%m%d)
# appended to the date of the tag, e.g. `make docker-rocm VERSION=2` for a second build of the day
VERSION ?=
DATED_TAG := $(DATE)$(if $(VERSION),-$(VERSION))

.PHONY: docker-rocm
docker-rocm:
	docker build --platform linux/amd64 -f docker/amd.Dockerfile \
	-t $(IMAGE):$(ROCM) \
	-t $(IMAGE):$(ROCM)-$(DATED_TAG) \
	.
