set(TARGET sd-cli)

get_filename_component(KANDINSKY_DGL "${CMAKE_CURRENT_SOURCE_DIR}/../../dgl-templates/kandinsky_s2v/lite-distill.dgl" ABSOLUTE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KANDINSKY_DGL}")
file(READ "${KANDINSKY_DGL}" KANDINSKY_SOURCE)
get_filename_component(KANDINSKY_PRO_DGL "${CMAKE_CURRENT_SOURCE_DIR}/../../dgl-templates/kandinsky_s2v/pro-distill.dgl" ABSOLUTE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KANDINSKY_PRO_DGL}")
file(READ "${KANDINSKY_PRO_DGL}" KANDINSKY_PRO_SOURCE)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kandinsky_s2v_script.h"
    CONTENT "#pragma once\ninline constexpr char kandinsky_s2v_source[] = R\"SD_DGL(${KANDINSKY_SOURCE})SD_DGL\";\ninline constexpr char kandinsky_pro_source[] = R\"SD_DGL(${KANDINSKY_PRO_SOURCE})SD_DGL\";\n")

add_executable(${TARGET}
    ../common/common.cpp
    ../common/dgl_model_sources.cpp
    ../common/log.cpp
    ../common/media_io.cpp
    main.cpp
    dgl.cpp
    dgl_args.cpp
    media_input.cpp
    metadata_report.cpp
)
if(APPLE)
    sd_set_macos_rpaths(${TARGET})
endif()
target_include_directories(${TARGET} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
)
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries(${TARGET} PRIVATE stable-diffusion zip ${CMAKE_THREAD_LIBS_INIT})
sd_add_download(${TARGET})
target_compile_features(${TARGET} PUBLIC c_std_11 cxx_std_17)

set(SD_DGL_BUILTIN_CATALOG "${PROJECT_SOURCE_DIR}/docs/dgl-builtins.md")
add_custom_target(dgl-update-builtins
    COMMAND $<TARGET_FILE:${TARGET}> -M dgl --write-builtins "${SD_DGL_BUILTIN_CATALOG}"
    DEPENDS ${TARGET}
    VERBATIM)
add_custom_target(dgl-check-builtins
    COMMAND $<TARGET_FILE:${TARGET}> -M dgl --check-builtins "${SD_DGL_BUILTIN_CATALOG}"
    DEPENDS ${TARGET}
    VERBATIM)
