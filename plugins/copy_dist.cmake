# cmake -DFILES=a;b -DDESTINATION=dir -P copy_dist.cmake: copies files and bundles alike
file(REMOVE_RECURSE "${DESTINATION}")
foreach(item IN LISTS FILES)
  if(NOT EXISTS "${item}")
    message(FATAL_ERROR "missing build product: ${item}")
  endif()
  file(COPY "${item}" DESTINATION "${DESTINATION}")
endforeach()
