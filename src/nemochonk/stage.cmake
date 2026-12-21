# The staged engine and helper must be from the same build. Use the same
# identity check as the installer without writing into the installed tree.
file(SHA256 "${engine}" engine_hash)
file(SHA256 "${helper}" helper_hash)
get_filename_component(folder "${engine}" DIRECTORY)
file(WRITE "${folder}/BUILD.json.tmp"
  "{\"qualified\":false,\"files\":{\"mantic-nemochonk\":\"${engine_hash}\",\"libmantic_nemo_hip.so\":\"${helper_hash}\"}}\n")
file(RENAME "${folder}/BUILD.json.tmp" "${folder}/BUILD.json")
