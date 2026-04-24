#!/bin/bash
PYTHON_PATH="/Library/Frameworks/Python.framework/Versions/3.11/bin/python3"
PROJECT_DIR="/Users/a.deepikaharine/Downloads/PROJECT NEW/edge-security"

for service in sentry analyst shield dashboard; do
    FILE="/Library/LaunchDaemons/com.edgesecurity.$service.plist"
    sudo sed -i '' "s|python3|$PYTHON_PATH|g" "$FILE"
    sudo sed -i '' "s|sentry/sentry.py|$PROJECT_DIR/sentry/sentry.py|g" "$FILE"
    sudo sed -i '' "s|analyst/analyst.py|$PROJECT_DIR/analyst/analyst.py|g" "$FILE"
    sudo sed -i '' "s|shield/shield.py|$PROJECT_DIR/shield/shield.py|g" "$FILE"
    sudo sed -i '' "s|dashboard/app.py|$PROJECT_DIR/dashboard/app.py|g" "$FILE"
done
echo "Paths updated successfully!"
