"""The admin operations behind the gateway's memory console routes.

Each operation takes an actor envelope plus path, query and body parameters and returns a wire-shaped
result, so the gateway reaches it in-process today and over HTTP later. Nothing here imports a web
framework; the gateway owns authentication, the HTTP surface and the audit log.
"""
