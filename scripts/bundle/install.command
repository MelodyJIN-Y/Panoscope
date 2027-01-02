#!/bin/bash
# Installs Panoscope into this folder and nowhere else. To remove it, delete the folder.
cd "$(dirname "$0")" || exit 1
py=""
for v in 3.12 3.13 3.14; do                # 3.12 first: it is the one everything was tested on
  for p in "python$v" "/Library/Frameworks/Python.framework/Versions/$v/bin/python3" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" "$HOME/.local/bin/python$v"; do
    if command -v "$p" >/dev/null && "$p" -c 'import ssl, venv' 2>/dev/null; then py="$p"; break 2; fi
  done
done
if [ -z "$py" ]; then
  echo "Panoscope needs Python 3.12 or newer. Install it from https://www.python.org/downloads/ and run this again."; exit 1
fi
echo "Installing with $($py --version). This downloads other open-source packages and can take some minutes."
"$py" -m venv .venv && .venv/bin/python -m pip install -q --upgrade pip &&
  .venv/bin/python -m pip install -q "$(ls program/panoscope-*.whl)[app,agent,export,spatial]" ||
  { echo "It did not install. The lines above say why."; exit 1; }
if [ ! -f .env ]; then
  echo
  echo "To talk with the AI, paste your own Anthropic API key (it does not show as you paste), then press Return."
  echo "Or only press Return: everything but the AI works without one."
  read -rs key
  echo "For faster paper searches, paste your own NCBI API key in the same way (free, and optional). Or only press Return."
  read -rs ncbi
  if [ -n "$key$ncbi" ]; then
    (umask 077; printf '%s\n' ${key:+"ANTHROPIC_API_KEY=$key"} ${ncbi:+"NCBI_API_KEY=$ncbi"} > .env); echo "Kept in the file .env in this folder."
  fi
fi
echo
# Written here and not unpacked, so macOS lets it open with a double-click.
cat program/start.command > "Open Panoscope.command" && chmod +x "Open Panoscope.command"
echo "Installed. Next time, double-click \"Open Panoscope\" in this folder. It opens now."
exec bash "./Open Panoscope.command"
