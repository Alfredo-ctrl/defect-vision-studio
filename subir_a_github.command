#!/bin/bash
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "=================================================================="
echo "      SUBIR DEFECTVISION STUDIO A TU GITHUB (@Alfredo-ctrl)      "
echo "=================================================================="
echo ""
echo "Paso 1: Ve a https://github.com/new"
echo "Paso 2: Crea un repositorio publico llamado: defect-vision-studio"
echo "        (Deja desmarcada la opcion de agregar README o gitignore)"
echo "Paso 3: Copia el enlace del repositorio."
echo ""
read -p "Pega aqui el enlace HTTPS (ejemplo: https://github.com/Alfredo-ctrl/defect-vision-studio.git): " REPO_URL

if [ -z "$REPO_URL" ]; then
    REPO_URL="https://github.com/Alfredo-ctrl/defect-vision-studio.git"
    echo "Usando enlace por defecto: $REPO_URL"
fi

git init
git branch -M main
git remote remove origin 2>/dev/null
git remote add origin "$REPO_URL"
git add .
git commit -m "feat: initial commit - DefectVision Studio explainable AI inspector with Grad-CAM"

echo ""
echo "Subiendo a GitHub..."
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "=================================================================="
    echo "  ¡FELICIDADES! DefectVision Studio ya esta en tu perfil de GitHub."
    echo "=================================================================="
else
    echo ""
    echo "Si te solicito credenciales, recuerda usar tu GitHub Personal Access Token."
fi

read -p "Presiona Enter para finalizar..."
