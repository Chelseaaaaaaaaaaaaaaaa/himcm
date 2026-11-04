# HiMCM team workspace

Shared drafts, mathematical models, code, figures, and progress updates for our HiMCM team.

**Browse:** [Drafts](drafts/) · [Progress](progress/) · [Research](research/) · [Code](code/) · [Figures](figures/) · [Data](data/)

## Publish in one command

Save your files in the appropriate folders, open a terminal in this repository, and run:

```bash
./publish "Explain the model assumptions and add the first results"
```

This commits changes in `drafts/`, `progress/`, `research/`, `code/`, `figures/`, and `data/`, incorporates teammates' published changes, and uploads to GitHub. The files and their history are then visible on this public repository.

To write and upload a quick progress note:

```bash
./publish --progress "Finished the sensitivity analysis; next: compare the two models."
```

To upload only selected files or folders:

```bash
./publish "Revise the introduction" drafts/chelsea/introduction.md
```

Use `./publish --help` for options. On Windows, run these commands in Git Bash.

## Join the team

1. Ask the repository owner to add your GitHub username under **Settings → Collaborators** and accept the invitation.
2. Clone the repository once:

   ```bash
   git clone https://github.com/Chelseaaaaaaaaaaaaaaaa/himcm.git
   cd himcm
   ```

   You can also choose **File → Clone Repository** in GitHub Desktop.

3. Configure your commit name and email if Git has not been set up:

   ```bash
   git config user.name "Your Name"
   git config user.email "YOUR_GITHUB_NOREPLY_EMAIL"
   ```

   Use the email shown in your own GitHub **Settings → Emails**.

4. Before editing, run `git pull --ff-only`. Save your work, then run `./publish "Describe your changes"`.

Pushing requires GitHub write access and Git authentication on your computer. If Git requests a password for an HTTPS connection, use a GitHub credential manager or sign in with `gh auth login` if GitHub CLI is installed. Your GitHub account password does not authenticate Git pushes. GitHub Desktop also supports committing and pushing through its interface.

## Where things go

| Folder | Contents |
| --- | --- |
| `drafts/<your-name>/` | Your paper sections, Markdown, LaTeX, Word files, and PDF drafts |
| `progress/` | Dated updates: completed work, findings, blockers, and next steps |
| `research/` | Reading notes, citations, and source links |
| `code/` | Models, analysis scripts, and notebooks |
| `figures/` | Charts, diagrams, and exported results |
| `data/` | Data the team is allowed to share publicly |
| `templates/` | Starting points for a draft section and a progress note |

Use separate folders or sections for each teammate to reduce editing conflicts. Keep file names descriptive, such as `drafts/chelsea/model-assumptions.md`. Word and PDF files can be uploaded, but simultaneous edits to them must be coordinated manually.

Everything pushed here is public. Keep credentials and private material outside the repository. The command honors `.gitignore`; it does not assess the contents of a document. It never force-pushes. If synchronization fails, it prints the problem and keeps your local work so you can resolve it.

See [CONTRIBUTING.md](CONTRIBUTING.md) for collaboration and conflict recovery.
