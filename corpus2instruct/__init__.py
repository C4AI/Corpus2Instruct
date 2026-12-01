"""Public Corpus2Instruct API.

The implementation namespace remains ``sft_dataset_creator`` so existing
plugins, imports and labeling runs retain their original identities.
"""

from sft_dataset_creator import (
    AssignedProjectConfig,
    BatchGenerationResult,
    BatchingConfig,
    MatrixProjectConfig,
    ProjectConfig,
    __version__,
    build_plan,
    execute_plan,
    export_run,
    load_config,
    publish_run,
    tune_project,
)

__all__ = [
    "AssignedProjectConfig",
    "BatchGenerationResult",
    "BatchingConfig",
    "MatrixProjectConfig",
    "ProjectConfig",
    "build_plan",
    "execute_plan",
    "export_run",
    "load_config",
    "publish_run",
    "tune_project",
]
