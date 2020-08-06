Here's a list of the Actions that are used in the fastai2 repo and fastai org:

GitHub Actions are defined in each repository's `.github/workflows` with either `.yml` or `.yaml` file extensions.  You can find a list of all of these files in the fastai organization [with this search query](https://github.com/search?q=org%3Afastai++extension%3Ayml+extension%3Ayaml+path%3A.github%2Fworkflows%2F&type=Code&ref=advsearch&l=&l=)

## Notes

While it is not feasible to walk through every single GitHub Action, here are some notes on some common uses of Actions and associated syntax you may encounter in many of the workflow files in the linked search query listed above.  All of the below examples are taken from real workflows in fastai.

### Workflow triggers

Actions workflows are [triggered by various GitHub events](https://docs.github.com/en/actions/reference/events-that-trigger-workflows) at the top of workflow files (`.github/workflows/*.yaml`).  In the below example, any push to the master branch OR a pull request will trigger the workflow to be run.  The [`pull_request_target`](https://docs.github.com/en/actions/reference/events-that-trigger-workflows#pull_request_target) event is a special flavor of a `pull_request` event that allows the workflow to have permissions to take actions like make a comment on a pull request. Finally, the [`workflow_dispatch`](https://docs.github.com/en/actions/reference/events-that-trigger-workflows#workflow_dispatch) event allows you to manually trigger workflows.

```yaml
name: CI
on: 
  workflow_dispatch: #allows repo admins to trigger this workflow from the Actions tab
  push:
    branches: 
      - master
  pull_request_target:
```

You can also schedule workflows to execute on a periodic basis with [`cron`](https://docs.github.com/en/actions/reference/events-that-trigger-workflows#schedule).

```yaml
name: Build fastai2 images
on: 
  schedule:
    - cron: '1 6 * * *'
  workflow_dispatch: #allows you to trigger manually
  push:
    branch:
      - master
    paths:
      - 'fastai2-build/**'
```

## TBD

🚧  Work in progress 🚧 