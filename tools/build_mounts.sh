# Sourced by build.sh and test.sh from the repository root.
build_mounts=(-v "$PWD:$PWD")
for dependency in third_party/llama.cpp third_party/llama.cpp-mtmd; do
  if [[ ! -f "$dependency/CMakeLists.txt" ]]; then
    echo "Missing $dependency. Run git submodule update --init --depth 1" >&2
    exit 1
  fi
  # In a linked worktree, submodule .git files can point outside the
  # checkout. CMake needs their Git directories to verify the pinned HEADs.
  # A standalone source archive has no .git files and uses tree digests.
  if [[ -f "$dependency/.git" && -f .git ]]; then
    git_dir=$(git -C "$dependency" rev-parse --absolute-git-dir)
    if [[ "$git_dir" != "$PWD/"* ]]; then
      build_mounts+=(-v "$git_dir:$git_dir:ro")
    fi
  fi
done
