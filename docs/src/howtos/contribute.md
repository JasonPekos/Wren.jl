# [Contributing to Wren](@id contributing)

This page provides a guide on the development practices in Wren, and how to make contributions to the project.

## Getting started

You will of course need a working Julia installation.

The Wren GitHub repository is a *monorepo*: it contains multiple Julia packages (WrenDists, WrenCore, and Wren itself) in a single repository.
This means that regardless of which package you are working on, you should clone the entire repository.

If you don't have push access to Wren, you will need to first [fork it on GitHub](https://github.com/JuliaBayes/Wren.jl/fork), and clone your fork.

!!! note "For maintainers"

    If you have push access to Wren, you can clone it directly and make a branch.
    It's customary but not necessary to prefix your branch name with your initials, so that it's easy to see who is working on what.

    ```bash
    git clone https://github.com/JuliaBayes/Wren.jl.git
    cd Wren.jl
    git checkout -b initials/my-branch-name
    ```

Next, you'll need to instantiate the Julia environment.
Suppose you want to work on WrenCore.
Then, you can run

```bash
cd WrenCore
julia --project=.

julia> ]instantiate
```

Wren uses Pkg's *workspace* feature, which ensures that each package is developed in the context of the other packages.
Wren and the WrenDists compatibility package both use the WrenCore in your checkout.
This feature requires at least Julia 1.12.
However, we recommend developing on 1.13, as precompilation is much faster on 1.13.

To try the MeasureBase integration from a checkout, start Julia with `julia --project=Wren`
at the repository root. Run `using Pkg; Pkg.instantiate()`, then `using Wren, Wren.Dists`.
To test an application that imports the standalone package, use `julia --project=WrenDists` and `using WrenDists`.

To try the branch in a separate application before HeterogeneousComputing 0.3 is registered, start Julia in that application's project and develop both packages from the same checkout.

```julia
using Pkg
Pkg.add(url="https://github.com/oschulz/HeterogeneousComputing.jl",
        rev="a6095166801f916cd227a45428f5e52b84729905")
checkout = "/path/to/Wren.jl"
Pkg.develop([PackageSpec(path=joinpath(checkout, p)) for p in ("Wren", "WrenDists")])
```

## Testing

Once you have made your changes, you should run the package tests.
You can do this the traditional way with `]test` from the Julia REPL in each package one by one.

!!! note "Save time by running targeted tests"

    For a change confined to the WrenDists compatibility package, run its tests.

    You can go even further and only run specific test files or testsets of a package.
    To do this, you will need to install [TestPicker.jl](https://github.com/theogf/TestPicker.jl); the tests in all Wren packages are already set up to use it.

When you are happy with your changes, you can push to your fork and open a pull request on GitHub.
GitHub will run tests for all the packages in the repo.

!!! note "Save GitHub runners by running targeted tests"

    Changes to WrenCore or shared files run all three suites. Changes confined to Wren or WrenDists run that package's suite.

    You cannot override these defaults to _increase_ the number of jobs run.
    However, you can apply further labels to _reduce_ the number of jobs run.
    For example, a WrenCore docstring change selects all three suites.
    The following labels can be applied to your PR to reduce the number of jobs run:

      - `CI: docs only` will skip all the tests and run only the docs job.
      - `CI: skip WrenDists` will skip the WrenDists tests.
      - `CI: skip WrenCore` will skip the WrenCore tests.
      - `CI: skip Wren` will skip the Wren tests.

## Formatting

Wren uses JuliaFormatter across the entire repository.

The easiest way to format your code is to install JuliaFormatter as a Pkg app:

```
julia> ]app add JuliaFormatter
```

Then, from the top level of the Wren directory, run

```
jlfmt --inplace .
```

Optionally, Wren also has a pre-commit hook that automatically formats your code on each commit.
To set this up, first install [`pre-commit`](https://pre-commit.com/), and then run from the top level of the repo

```
pre-commit install
```

## Changelogs

We require all code changes to be accompanied by a changelog entry.
These can be found in the `HISTORY.md` file of each package.

## Branch and version management

To keep track of semantic versioning in Wren packages, we maintain a separate long-lived `breaking` branch for the entire repository.

Any change that is backwards-incompatible on **any** of the three packages **must** be made on the `breaking` branch.
To do this, start your branch from `breaking` instead of `main`, and when opening a pull request on GitHub, select `breaking` as the base branch.

![Selecting the `breaking` branch as the base branch when opening a pull request on GitHub](../assets/branches.png)

When making a breaking change in a package, you should increment the minor version (i.e. 0.x.y -> 0.(x+1).0) in that package's `Project.toml` (unless the version of the package has already been incremented in the `breaking` branch, in which case you don't need to do anything).
When making a non-breaking change, you should increment the patch version (i.e. 0.x.y -> 0.x.(y+1)).

When WrenCore makes a breaking release, update the versions and compatibility bounds of Wren and WrenDists.
In simple cases all you need to do is to increment the patch version and update the compatibility entry in the `Project.toml`.
Please make sure to also include a changelog entry in the higher-level package (a short one is fine, e.g. "Update compatibility for WrenCore 0.x.y").

## Why a monorepo?

A major reason for the monorepo is to make it easier to develop multiple packages at a time.
Because these packages and their APIs are closely intertwined, a change in one can often necessitate changes in the others.
The monorepo structure makes it possible to run tests (using GitHub Actions) for all packages in the repo at once, and to make sure that changes to the packages are synchronised.

Whilst this can be handled with multiple repositories, for example by using the [`[sources]` section of `Project.toml`](https://pkgdocs.julialang.org/v1/toml-files/#sources-section), this is much more cumbersome.
In particular, it's difficult to iterate quickly on as you have to make a change in one repo, push it, and then update the other repo to point to the new version of the first repo.

Apart from this, there are numerous other benefits of this (this list is probably not even exhaustive):

  - PRs and changes can be reviewed within the context of the entire project, instead of having to jump between different PRs on different repos.
  - It's easier to move code between packages (just do it in one PR, instead of synchronising multiple PRs across multiple repos).
  - It's easier to get started with development as you only need to clone one repo and instantiate the workspace, as opposed to cloning and `Pkg.dev`-ing multiple folders.

Finally, another (less technical) reason for this is simply that the three packages are spiritually part of a single project.
For example, the documentation for Wren (in the `docs` folder) is intended to cover the entire repo, not a specific package.
That's why it lives in the root of the repo, instead of under one of the packages.
This also means that, for example, GitHub issues can be centralised instead of being scattered across multiple repositories.

## Information for maintainers

Unless you are maintaining the Wren repo, you probably do not need to think too much about everything in this section.

### Tagging new releases

To trigger a release of WrenDists, you can use the usual JuliaRegistrator comment but additionally with `subdir=WrenDists` (likewise for WrenCore and Wren).
Please make sure to include the release notes!
(It's not fatal if you forget, but you'll have to go and change the description of the GitHub release after that.)

```
@JuliaRegistrator register subdir=WrenDists

Release notes:

[...]
```

It can often be the case that you want to simultaneously release a version of two packages from the same repository commit.
For example, this might be because there's a breaking change in WrenCore that necessitated a patch update in Wren.
To do so, write one comment per release.
However, in this scenario, **note that you will need to wait for the WrenCore breaking release to be registered before you can register the Wren release** (since the Wren release will depend on the new version of WrenCore).

### Docs deployment

Everything in this section refers to the 'stable' version of the docs, which is built by the docs workflow whenever a new tag is pushed.
But... a tag of *which* package?

As described above, conceptually the docs are intended to cover the entire repo (i.e. the entire Wren family), not just a single package.
However, due to [the way Documenter.jl works for monorepos](https://documenter.juliadocs.org/stable/man/hosting/#Deploying-from-a-monorepo), it proves easiest for us to deploy the built docs together with new versions of **Wren**.
This means that Documenter generates one version of the docs in the `gh-pages` branch for each newly released tag of Wren.

Releases of WrenCore or WrenDists cannot be directly represented in the built docs.
That means that, for example, if you are looking for the docs corresponding to version X.Y.Z of WrenCore, you will not be able to click on a link in the docs to get there.

Wren releases include the documentation for their versions of WrenCore and the distribution constructors.
Changes confined to WrenDists reach the published documentation with the next Wren release.
**In such cases, it is permissible (and, if there are docs changes, strongly encouraged) to create a new patch release of Wren simply to force the published docs to be updated.**
The corresponding changelog entry in Wren should indicate that the release was made solely to update the built docs.
