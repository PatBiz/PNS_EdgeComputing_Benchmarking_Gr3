#!/bin/bash
# Génère les fichiers TensorRT .engine à partir des modèles ONNX
# À exécuter sur la Jetson avec: bash generate_tensorrt_engines.sh

set -e

MODELS_DIR="models"
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "🚀 Génération des fichiers TensorRT .engine avec trtexec"
echo "   Répertoire: $WORK_DIR"
echo ""

# Chemin de trtexec
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

# Vérifier que trtexec existe
if [ ! -f "$TRTEXEC" ]; then
    echo "❌ Erreur: trtexec n'est pas trouvé à $TRTEXEC"
    echo "   Installe TensorRT via: sudo apt install tensorrt"
    exit 1
fi

# Les modèles à générer
declare -a MODELS=(
    "models/ball_yolo26n_320_fp32.onnx:ball_yolo26n_320_fp32.engine:"
    "models/ball_yolo26n_320_fp32.onnx:ball_yolo26n_320_fp16.engine:--fp16"
    "models/ball_yolo26n_640_fp32.onnx:ball_yolo26n_640_fp16.engine:--fp16"
)

cd "$WORK_DIR"

for i in "${!MODELS[@]}"; do
    IFS=':' read -r ONNX_PATH ENGINE_NAME PRECISION <<< "${MODELS[$i]}"

    echo "[$(($i+1))/3] Génération: $ENGINE_NAME"
    echo "    Source: $ONNX_PATH"
    echo "    Précision: $PRECISION"

    if [ ! -f "$ONNX_PATH" ]; then
        echo "    ❌ Erreur: $ONNX_PATH non trouvé!"
        exit 1
    fi

    OUTPUT_PATH="$MODELS_DIR/$ENGINE_NAME"

    # Générer le fichier .engine avec trtexec
    $TRTEXEC \
        --onnx="$ONNX_PATH" \
        --saveEngine="$OUTPUT_PATH" \
        --useCudaGraph \
        --useSpinWait \
        $PRECISION \
        --verbose 2>&1 | grep -E "(Building|Success|Error)" || true

    if [ -f "$OUTPUT_PATH" ]; then
        SIZE=$(ls -lh "$OUTPUT_PATH" | awk '{print $5}')
        echo "    ✅ Généré: $OUTPUT_PATH ($SIZE)"
    else
        echo "    ❌ Erreur: génération échouée!"
        exit 1
    fi
    echo ""
done

echo "✅ Tous les fichiers .engine ont été générés!"
echo "   Localisation: $MODELS_DIR/"
echo ""
echo "Tu peux maintenant lancer le benchmark TensorRT:"
echo "   ./run_jetson_benchmark.sh"
echo "   > Choix [1-4]: 3"
