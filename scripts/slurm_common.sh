#!/usr/bin/env bash
# slurm_common.sh — shared helpers for this project's Slurm jobs (copied from nemo-extractor).
# Source este arquivo em cada sbatch APÓS sourcear o config.env:
#   source "${PROJECT_DIR}/scripts/slurm_common.sh"

# =============================================================================
# require_vars VAR1 VAR2 ...
# Verifica que cada variável está definida e não está vazia.
# =============================================================================
require_vars() {
    local _missing=0
    for _var in "$@"; do
        if [[ -z "${!_var:-}" ]]; then
            echo "[ERRO] Variável obrigatória não definida: ${_var}"
            echo "       Verifique o config.env e preencha o campo '<<< PREENCHER'."
            _missing=1
        fi
    done
    [[ $_missing -eq 0 ]] || exit 1
}

# =============================================================================
# load_handoff
# Carrega UPSTREAM_HANDOFF_FILE se definido e o arquivo existir.
# Chamar ANTES de require_vars — o handoff pode definir variáveis obrigatórias.
# =============================================================================
load_handoff() {
    if [[ -n "${UPSTREAM_HANDOFF_FILE:-}" ]]; then
        if [[ -f "${UPSTREAM_HANDOFF_FILE}" ]]; then
            echo "[HANDOFF] Carregando integração de pipeline: ${UPSTREAM_HANDOFF_FILE}"
            # shellcheck source=/dev/null
            source "${UPSTREAM_HANDOFF_FILE}"
        else
            echo "[AVISO] UPSTREAM_HANDOFF_FILE definido mas não encontrado: ${UPSTREAM_HANDOFF_FILE}"
            echo "         Continuando com as variáveis do config.env..."
        fi
    fi
}

# =============================================================================
# lazy_build IMAGE_NAME DOCKERFILE_PATH [BUILD_CONTEXT]
# Verifica se a imagem existe no nó de computação; se não, faz o build.
# Usar para imagens buildadas localmente (ex: data-scraping, nemo-curator).
# IMPORTANTE: executado sempre no nó de computação via sbatch — nunca no login.
# =============================================================================
lazy_build() {
    local _image="$1"
    local _dockerfile="$2"
    local _context="${3:-$(dirname "$2")}"
    if docker image inspect "${_image}" &>/dev/null; then
        echo "[BUILD] Imagem ${_image} já presente no nó. Pulando build."
    else
        echo "[BUILD] Imagem ${_image} não encontrada. Iniciando build no nó de computação..."
        docker build --no-cache --progress=plain \
            -t "${_image}" \
            -f "${_dockerfile}" \
            "${_context}"
        echo "[BUILD] Build concluído: ${_image}"
    fi
}

# =============================================================================
# lazy_pull IMAGE_NAME
# Verifica se a imagem existe no nó de computação; se não, faz o pull do registry.
# Usar para imagens de Docker Hub ou registries externos.
# IMPORTANTE: executado sempre no nó de computação via sbatch — nunca no login.
# =============================================================================
lazy_pull() {
    local _image="$1"
    if docker image inspect "${_image}" &>/dev/null; then
        echo "[PULL] Imagem ${_image} já presente no nó. Pulando pull."
    else
        echo "[PULL] Imagem ${_image} não encontrada. Iniciando pull no nó de computação..."
        docker pull "${_image}"
        echo "[PULL] Pull concluído: ${_image}"
    fi
}

# =============================================================================
# check_disk_space PATH MIN_GB
# Verifica espaço livre no scratch antes do stage-in. Aborta se insuficiente.
# =============================================================================
check_disk_space() {
    local _path="$1"
    local _min_gb="${2:-50}"
    local _free_gb
    _free_gb=$(df -BG "${_path}" 2>/dev/null | awk 'NR==2 {gsub("G",""); print $4}')
    if [[ -z "${_free_gb}" ]]; then
        echo "[AVISO] Não foi possível verificar espaço em disco em ${_path}. Continuando..."
        return 0
    fi
    if [[ $_free_gb -lt $_min_gb ]]; then
        echo "[ERRO] Espaço insuficiente em ${_path}: ${_free_gb}G livre, mínimo ${_min_gb}G necessário."
        exit 1
    fi
    echo "[DISCO] ${_free_gb}G livres em ${_path} (mínimo: ${_min_gb}G). OK."
}

# =============================================================================
# verify_exit EXIT_CODE STAGE_NAME
# Aborta o job se o container retornou código de erro não-zero.
# =============================================================================
verify_exit() {
    local _exit="$1"
    local _stage="${2:-container}"
    if [[ $_exit -ne 0 ]]; then
        echo "[ERRO] ${_stage} falhou com exit=${_exit}. Abortando job."
        exit "${_exit}"
    fi
}

# =============================================================================
# cleanup_scratch SCRATCH_DIR IMAGE_NAME
# Remove o scratch usando Docker (para arquivos root-owned), com fallback para rm.
# =============================================================================
cleanup_scratch() {
    local _scratch_dir="$1"
    local _image="$2"
    if [[ -z "${_scratch_dir:-}" ]] || [[ ! -d "${_scratch_dir}" ]]; then
        return 0
    fi
    echo "[CLEANUP] Removendo scratch: ${_scratch_dir}"
    local _parent; _parent=$(dirname "${_scratch_dir}")
    local _name; _name=$(basename "${_scratch_dir}")
    docker run --rm \
        --name "$(container_name cleanup)" \
        --label "project=${PROJECT_NAME:-proj}" \
        --label "role=cleanup" \
        -v "${_parent}:/to_clean" \
        "${_image}" \
        rm -rf "/to_clean/${_name}" 2>/dev/null \
    || rm -rf "${_scratch_dir}" 2>/dev/null \
    || true
}

# =============================================================================
# cleanup_orphan_scratches IMAGE PATTERN [PATTERN ...]
# Remove scratches órfãos em SCRATCH_BASE que casam com pelo menos um dos globs.
# Idade mínima (modificação) em minutos: CLEANUP_MIN_AGE_MIN (default 60).
# Permite múltiplos padrões — útil para limpar legacy prefixes após renomeações.
# Loga avisos quando uma remoção falha em vez de engolir silenciosamente.
# =============================================================================
cleanup_orphan_scratches() {
    local _image="$1"
    shift
    local _min_age="${CLEANUP_MIN_AGE_MIN:-60}"
    [[ $# -eq 0 ]] && return 0
    [[ -z "${SCRATCH_BASE:-}" ]] || [[ ! -d "${SCRATCH_BASE}" ]] && return 0
    echo "[CLEANUP] SCRATCH_BASE=${SCRATCH_BASE} | idade>${_min_age}min | padrões: $*"
    local _name_expr=( '(' )
    local _i=0
    for _pat in "$@"; do
        [[ $_i -gt 0 ]] && _name_expr+=( -o )
        _name_expr+=( -name "${_pat}" )
        _i=$((_i + 1))
    done
    _name_expr+=( ')' )
    # Job ids ainda ativos na fila. Sem isso, uma task que roda mais que
    # CLEANUP_MIN_AGE_MIN tem o scratch apagado por uma task irmã que inicia
    # depois — e morre no stage-out, após já ter feito todo o trabalho.
    # Aconteceu no data-scraping (job 7712): a task 32 apagou o scratch das
    # tasks 28 e 31 em execução. Aqui o risco é maior: extração em GPU roda horas.
    # %A = job id da task; %F = job id do array (é o usado no nome do scratch).
    local _active=" "
    if command -v squeue &>/dev/null; then
        _active=" $(squeue -h -u "${USER:-$(whoami)}" -o '%A %F' 2>/dev/null | tr '\n' ' ') "
    fi

    local _count=0 _failed=0 _kept=0
    while IFS= read -r -d '' _orphan; do
        local _p _b
        _p=$(dirname "${_orphan}"); _b=$(basename "${_orphan}")

        # Preserva se QUALQUER número no nome corresponder a job ativo. O viés é
        # deliberado: preservar demais só adia a limpeza; apagar de menos destrói
        # trabalho em andamento.
        local _jid _skip=0
        for _jid in $(grep -oE '[0-9]+' <<< "${_b}"); do
            if [[ "${_active}" == *" ${_jid} "* ]]; then
                echo "[CLEANUP] Preservando ${_b} — job ${_jid} ainda ativo"
                _kept=$((_kept + 1)); _skip=1; break
            fi
        done
        [[ ${_skip} -eq 1 ]] && continue

        _count=$((_count + 1))
        echo "[CLEANUP] Removendo: ${_orphan}"
        if docker run --rm \
                --name "$(container_name cleanup "${_count}")" \
                --label "project=${PROJECT_NAME:-proj}" --label "role=cleanup" \
                -v "${_p}:/to_clean" "${_image}" \
                rm -rf "/to_clean/${_b}" 2>/dev/null; then
            :
        elif rm -rf "${_orphan}" 2>/dev/null; then
            :
        else
            echo "[WARN] Cleanup falhou para ${_orphan} (root-owned? imagem indisponível?)"
            _failed=$((_failed + 1))
        fi
    done < <(find "${SCRATCH_BASE}" -maxdepth 1 -mindepth 1 "${_name_expr[@]}" \
        -type d -mmin "+${_min_age}" -print0 2>/dev/null)
    echo "[CLEANUP] Total: ${_count} removidos, ${_kept} preservados (job ativo), ${_failed} falhas."
}

# =============================================================================
# container_name ROLE [STEP]
# Nome rastreável e único de container Docker:
#   ${PROJECT_NAME}-${ROLE}-${JOBID}[-t${TASK}][-${STEP}]
# JOBID = SLURM_ARRAY_JOB_ID | SLURM_JOB_ID | "local".
# TASK  = SLURM_ARRAY_TASK_ID (somente em array job).
# Sanitiza para o charset aceito pelo Docker ([A-Za-z0-9][A-Za-z0-9_.-]*).
# =============================================================================
container_name() {
    local _role="$1" _step="${2:-}"
    local _job="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
    local _name="${PROJECT_NAME:-proj}-${_role}-${_job}"
    [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] && _name="${_name}-t${SLURM_ARRAY_TASK_ID}"
    [[ -n "${_step}" ]] && _name="${_name}-${_step}"
    printf '%s' "${_name}" | tr -c 'A-Za-z0-9_.-' '-'
}

# =============================================================================
# write_handoff OUTPUT_DIR KEY=VALUE ...
# Escreve .pipeline_handoff.env no diretório de output para o próximo projeto.
# =============================================================================
write_handoff() {
    local _output_dir="$1"
    shift
    local _handoff_file="${_output_dir}/.pipeline_handoff.env"
    {
        echo "# Pipeline handoff — gerado automaticamente por $(basename "$0")"
        echo "# Gerado em: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "# Job: ${SLURM_JOB_ID:-local} em ${SLURMD_NODENAME:-$(hostname)}"
        echo ""
        for _kv in "$@"; do
            echo "${_kv}"
        done
    } > "${_handoff_file}"
    echo "[HANDOFF] Arquivo de integração escrito em: ${_handoff_file}"
}
