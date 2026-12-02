# Streamlit Community Cloud deployment

## What the cloud demo can and cannot do

The root `requirements.txt` is intentionally lightweight. The default Streamlit app accepts an image upload, extracts a few German claim fields using a transparent keyword baseline, and routes the case to human review. It does not need PyTorch, CarDD or model weights to start.

Streamlit Community Cloud runs on a separate cloud machine. It cannot read files stored on your Mac. Do not add the CarDD dataset or local model checkpoints to GitHub. Do not deploy CarDD-derived images, weights or outputs until the licence owner has expressly authorised the relevant hosting and sharing.

## Connect GitHub

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Authorise Streamlit for the repository access you need.
3. For a private repository, open workspace Settings → Linked accounts → Source control and grant private-repository access.
4. The GitHub account used to deploy must have admin permission on the repository.

## Deploy this app

1. Push the project source to the GitHub branch you want to deploy.
2. In Community Cloud, select Create app.
3. Select repository: `tarunmazumdertm-source/hfu-car-insurance-ai`.
4. Select branch: `main` for a stable demo, or `develop` while testing.
5. Set app file path: `app.py`.
6. Select Python 3.12 in advanced settings.
7. Deploy. The root `requirements.txt` is used for the app environment.

When pushing code updates, Community Cloud detects changes and redeploys. Dependency changes in `requirements.txt` trigger dependency installation. Pin and test dependencies before pushing.

## Private/public access

Choose app visibility deliberately. A public app can be viewed by anyone and may be indexed by search engines. A private app is preferable for a university demonstration limited to invited viewers. Review the current Community Cloud sharing settings before deployment.

## If the deployment fails

- Check Community Cloud logs.
- Confirm `app.py` is in the repository root.
- Confirm `requirements.txt` is also in the root.
- Keep PyTorch and training-only libraries out of the cloud requirements unless the cloud app actually imports them.
- Verify Python 3.12 and the package versions locally first.
