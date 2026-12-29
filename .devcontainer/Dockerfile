# Imagen del Codespace: Python 3.12 sobre Debian bookworm.
# La imagen base trae el repositorio apt de Yarn con una clave de firma caducada
# (NO_PUBKEY 62D54FD4003F6525): "apt-get update" falla y no se puede instalar Docker.
# No usamos Yarn, así que quitamos ese repositorio.
FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

RUN grep -rl "dl.yarnpkg.com" /etc/apt/sources.list.d/ 2>/dev/null | xargs -r rm -f