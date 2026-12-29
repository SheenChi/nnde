# Publish NNDE

Use `nnde` as the repository name and **NNDE · Neural Network Dataflow Explorer** as the display name. The local build never creates remotes, publishes packages or changes a hosted repository.

## GitHub

After reviewing the candidate, create an empty repository and push only the reviewed main branch and release tag. The [Git guide](git.md) covers the commands. With GitHub CLI authenticated and REPO set to the intended owner/name, run this in the source root to set the About description and add the [suggested topics](../deploy/github-topics.txt).

```sh
gh repo edit "${REPO:?Set REPO to owner/name}" \
  --description "Visualize neural networks, trace PyTorch tensors and run ONNX models in the browser. Expand layers and compare intermediate outputs on one graph." \
  --add-topic "$(paste -sd, deploy/github-topics.txt)"
gh repo view "$REPO" --json description,repositoryTopics
```

Topics are [repository metadata](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/classifying-your-repository-with-topics). Committing a text file alone does not apply them. Check existing topics before adding the list. Use the [CLI reference](https://cli.github.com/manual/gh_repo_edit) for individual changes.

Attach the viewer HTML, wheel, source archive and checksums to the release. Point the repository website field at the verified Space after deployment. The videos contain synthetic speech based on a reference voice. Confirm permission to distribute this voice in both languages before publishing. The reference audio and synthesis workspace are excluded.

## Hugging Face Spaces

Create a Static HTML Space. Upload only the contents of the static output directory at the Space root. Its [Space configuration](https://huggingface.co/docs/hub/spaces-config-reference) includes the title, short description and tags. Keep its README in place. Add a link back to the GitHub repository once live.

```sh
python -m deploy.build_space ../nnde-static
```

Open the deployed app in a fresh browser. Run the embedded ONNX example, follow a branch, open a recorded PyTorch trace and inspect Tensor Diff. The static site has no Python service. Repository imports depend on upstream availability and browser access rules.

## Review before building

Check the [license inventory](licenses.md) and [data boundaries](../SECURITY.md). Audit every new example, screen capture, audio track and archived file before staging. Review the Git history and author metadata as well. Keep `deploy/public-files.txt` synchronized with the intended release. The package command copies only listed files from the frozen tree. The Git host publishes all pushed history independently of that list.

For the full replay, first review the [pinned model sources](fixture-sources.md), then run `python -m deploy.fixtures`. This retrieves only pinned JSON configuration and preprocessing metadata, verifies the SHA-256 values and reconstructs local ignored test files. For offline setup pass `--cache PATH` with files named by full revision, appending `.pre` for processor files. Run the [release checks](release.md). Regular use, the browser viewer and the lightweight CI tests need none of these downloads.
