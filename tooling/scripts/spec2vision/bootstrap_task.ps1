param(
    [Parameter(Mandatory = $true)]
    [string]$TaskId
)

# AI-ANCHOR: tooling: spec task bootstrap
$target = "specs/tasks/$TaskId"
if (Test-Path $target) {
    Write-Error "Task folder already exists: $target"
    exit 1
}

New-Item -ItemType Directory -Path $target | Out-Null
Copy-Item "specs/templates/spec2vision-task-template/spec.template.yaml" "$target/spec.yaml"
Copy-Item "specs/templates/spec2vision-task-template/evaluation.template.yaml" "$target/evaluation.yaml"
Copy-Item "specs/templates/spec2vision-task-template/run_protocol.template.yaml" "$target/run_protocol.yaml"

Write-Host "Created task scaffold at $target"
