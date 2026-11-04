# Working together

## A normal work session

```bash
git pull --ff-only
# Edit files in drafts/, progress/, research/, code/, figures/, or data/.
./publish "Describe what changed"
```

Keep commits focused and use your own draft folder when working in parallel. Agree on ownership before editing a shared Word file or notebook.

For a change you want reviewed before it reaches `main`, create a branch first:

```bash
git switch -c your-name/model-revision
./publish "Revise the model" drafts/your-name/
```

The command publishes the current branch. Open a pull request on GitHub to propose merging it into `main`.

## Progress notes

```bash
./publish --progress "Completed: baseline model. Finding: results depend strongly on demand. Next: test a wider parameter range."
```

This also publishes changes in the standard work folders. To upload a progress file by itself, write it first and use an explicit path:

```bash
./publish "Update today's progress" progress/your-note.md
```

## If publishing stops

- **Authentication or permission error:** sign in to GitHub for command-line Git and check that you accepted the collaborator invitation. A public repository allows anyone to read it, but only authorized people can push directly.
- **No commit identity:** set `git config user.name` and `git config user.email` as described in the README.
- **Merge conflict:** run `git status`, open the listed files, keep the intended content, remove conflict markers, then run `git add` on the resolved files and `git commit`. Run `./publish "Continue after resolving the merge"` to upload. Ask the other author when the intended result is unclear.
- **Uncommitted changes prevent merging:** save those changes in a commit or stash them yourself, then retry. The command does not automatically stash or discard your work.
- **Someone pushed again during your upload:** run the same command again to synchronize and retry.
- **Large file rejected:** reduce the file or use Git LFS before retrying. Do not store generated caches or unnecessary binary output in Git.

Use `git status` to inspect the current state. A failed network upload can leave a valid local commit waiting to be pushed; the command can upload it on the next run even when there are no new file changes.

## Repository maintenance

The default publishing command only stages the standard work folders. Include other files explicitly when updating the workspace itself:

```bash
./publish "Improve the team guide" README.md CONTRIBUTING.md
```

Repository owner: invite teammates at <https://github.com/Chelseaaaaaaaaaaaaaaaa/himcm/settings/access>.
