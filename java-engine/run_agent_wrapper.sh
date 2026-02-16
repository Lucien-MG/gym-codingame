#!/bin/bash
CLASSPATH="$1"
AGENT_CLASS="$2"
AGENT_ID="$3"

# Log startup
echo "Starting Agent $AGENT_ID with class $AGENT_CLASS" > "/tmp/gym_agent_wrapper_$AGENT_ID.log"
echo "Classpath: $CLASSPATH" >> "/tmp/gym_agent_wrapper_$AGENT_ID.log"

# Execute Java
# Redirect stderr to error log
# Redirect stdout to stdout (for game engine)
# Redirect stdin from stdin (for game engine)
exec java -cp "$CLASSPATH" "$AGENT_CLASS" 2>> "/tmp/gym_agent_error_$AGENT_ID.log"
