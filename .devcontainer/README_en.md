# MindIE-SD DevContainer Step-by-Step Guide

This guide addresses the problem of "quickly setting up a build environment on my machine and running it properly", helping you create an isolated and reproducible development environment. The following steps describe how to set up this development container.

## Step 1: Install the required software and related extensions

- [Docker Desktop](https://www.docker.com/products/docker-desktop)
- [Visual Studio Code](https://code.visualstudio.com/)
- [Visual Studio extension Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)

## Startup

1. Clone the repository

    ```bash
    git clone https://gitcode.com/Ascend/MindIE-SD.git
    cd MindIE-SD
    ```

2. Open the project in VS Code

    ```shell
    code .
    ```

3. Press `F1` or `Ctrl + Shift + P` and enter `Dev Containers: Reopen in Container`

4. Select a configuration method

5. The container starts. Wait until the startup is complete

## Build

1. To configure the build concurrency, open `cpu\.devcontainer.json`
2. Locate the container environment variable `containerEnv`, and configure `BUILD_JOB_NUM` based on your machine
3. Run `python setup.py build` to perform a local build
