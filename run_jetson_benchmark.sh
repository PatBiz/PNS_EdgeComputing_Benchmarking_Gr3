#!/bin/bash
# Script pour lancer des benchmarks Jetson Orin Nano
# CPU vs GPU vs TensorRT
# À exécuter directement sur la Jetson

set -e

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "🚀 Jetson Orin Nano Benchmark Suite"
echo "   Répertoire de travail: $WORK_DIR"
echo "   Résultats: $WORK_DIR/results/jetson_*_benchmark_$TIMESTAMP"
echo ""

# Configuration système pour benchmarks stables
echo "⚙️  Configuration système pour reproductibilité maximale..."
echo "   • Mode performance maximal (nvpmodel -m 0)"
echo "   • Verrouillage des clocks (jetson_clocks)"
echo "   • Nettoyage des caches"
echo "   • Arrêt des services non-essentiels"
echo ""

sudo nvpmodel -m 0
sudo jetson_clocks

# Arrêter les services non-essentiels pour benchmark
echo "🛑 Arrêt des services non-essentiels..."
sudo systemctl stop bluetooth 2>/dev/null || true
sudo systemctl stop avahi-daemon 2>/dev/null || true
sudo systemctl stop cups 2>/dev/null || true

# Vider les caches avant chaque benchmark
cleanup_caches() {
  echo "🧹 Nettoyage des caches système..."
  sudo bash -c "echo 3 > /proc/sys/vm/drop_caches"
  sleep 2  # Laisser le système se stabiliser
}

echo "✅ Système configuré pour reproductibilité maximale"
echo ""

# Menu
echo "Sélectionnez le benchmark à lancer:"
echo "1) CPU-only (ONNX + CPUExecutionProvider)"
echo "2) GPU (ONNX + CUDA)"
echo "3) TensorRT (GPU ultra-optimisé - nécessite .engine)"
echo "4) Tous (CPU → GPU → TensorRT)"
echo ""
read -p "Choix [1-4]: " choice

run_cpu_benchmark() {
  echo "📊 Lancement benchmark CPU..."
  cleanup_caches
  cd "$WORK_DIR"
  python benchmark/run_benchmark.py \
    --config benchmark/configs/benchmark_matrix_jetson_cpu.json \
    --target jetson_orin \
    --reps 3 \
    --duration 60 \
    --idle-duration 60 \
    --warmup 50 \
    --seed 42 \
    --out-dir "$WORK_DIR/results/jetson_cpu_benchmark_$TIMESTAMP"
  echo "✅ CPU benchmark terminé!"
}

run_gpu_benchmark() {
  echo "📊 Lancement benchmark GPU (ONNX CUDA)..."
  cleanup_caches
  cd "$WORK_DIR"
  python benchmark/run_benchmark.py \
    --config benchmark/configs/benchmark_matrix_jetson_gpu.json \
    --target jetson_orin \
    --reps 3 \
    --duration 60 \
    --idle-duration 60 \
    --warmup 50 \
    --seed 42 \
    --out-dir "$WORK_DIR/results/jetson_gpu_benchmark_$TIMESTAMP"
  echo "✅ GPU benchmark terminé!"
}

run_trt_benchmark() {
  echo "📊 Lancement benchmark TensorRT..."
  echo "⚠️  Vérification des fichiers .engine..."

  if ! ls "$WORK_DIR/models"/*.engine > /dev/null 2>&1; then
    echo "❌ Aucun fichier .engine trouvé!"
    echo "   Générez-les avec:"
    echo "   python3 << 'PYTHON'"
    echo "from ultralytics import YOLO"
    echo "YOLO('models/ball_yolo26n.pt').export(format='engine', device=0)"
    echo "PYTHON"
    return 1
  fi

  cleanup_caches
  cd "$WORK_DIR"
  python benchmark/run_benchmark.py \
    --config benchmark/configs/benchmark_matrix_jetson_trt.json \
    --target jetson_orin \
    --reps 3 \
    --duration 60 \
    --idle-duration 60 \
    --warmup 50 \
    --seed 42 \
    --out-dir "$WORK_DIR/results/jetson_trt_benchmark_$TIMESTAMP"
  echo "✅ TensorRT benchmark terminé!"
}

case $choice in
  1)
    run_cpu_benchmark
    ;;
  2)
    run_gpu_benchmark
    ;;
  3)
    run_trt_benchmark
    ;;
  4)
    run_cpu_benchmark
    echo ""
    run_gpu_benchmark
    echo ""
    run_trt_benchmark
    ;;
  *)
    echo "Choix invalide"
    exit 1
    ;;
esac

echo ""
echo "✅ Benchmark terminé!"
echo "📂 Résultats: $WORK_DIR/results/jetson_*_benchmark_$TIMESTAMP"
echo ""
echo "📊 Pour voir les résultats:"
echo "   cat $WORK_DIR/results/jetson_cpu_benchmark_$TIMESTAMP/manifest.json | python3 -m json.tool"
echo "   cat $WORK_DIR/results/jetson_gpu_benchmark_$TIMESTAMP/manifest.json | python3 -m json.tool"
echo "   cat $WORK_DIR/results/jetson_trt_benchmark_$TIMESTAMP/manifest.json | python3 -m json.tool"
echo ""
echo "📊 Pour comparer tous les runs:"
echo "   ls -la $WORK_DIR/results/ | grep jetson"
