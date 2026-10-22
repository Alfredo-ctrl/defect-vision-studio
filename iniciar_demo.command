#!/bin/bash
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "=================================================================="
echo "      INICIANDO DEFECTVISION STUDIO — ALFREDO-CTRL               "
echo "=================================================================="
echo ""
echo "Abriendo la interfaz web de inspección en tu navegador..."
open "$DIR/web/index.html"

echo ""
echo "¡Listo! El estudio interactivo esta abierto en tu navegador."
echo "Puedes probar piezas industriales, inyectar defectos y ver mapas Grad-CAM."
echo ""
read -p "Presiona Enter para cerrar esta ventana..."
