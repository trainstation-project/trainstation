IMAGE := ghcr.io/trainstation-project/trainstation
DATE := $(shell date +%Y%m%d)

.PHONY: docker-rocm
docker-rocm:
	docker build --platform linux/amd64 -f clusters/national-compute/Dockerfile \
	-t $(IMAGE):rocm10.0 \
	-t $(IMAGE):rocm10.0-$(DATE) \
	.
