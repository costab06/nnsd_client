if(NOT EXISTS "${OUTPUT}")
    string(RANDOM LENGTH 64 ALPHABET 0123456789abcdef ADMIN_KEY)
    file(WRITE "${OUTPUT}" "[ { \"id\": \"admin\", \"name\": \"Admin\", \"apiKey\": \"${ADMIN_KEY}\", \"dataRoot\": \"\", \"maxConcurrentJobs\": 100, \"isAdmin\": true } ]\n")
endif()
