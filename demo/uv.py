"""Run native xatlas UV unwrapping without blocking the web process's GIL."""

from __future__ import annotations

from multiprocessing import get_context


def _unwrap(connection, vertices, faces):
    try:
        import xatlas

        print(f"UV worker: {len(vertices)} vertices, {len(faces)} faces", flush=True)
        vmapping, indices, uvs = xatlas.parametrize(vertices, faces)
        connection.send((None, (vertices[vmapping], indices, uvs)))
    except Exception as exc:
        connection.send((f"{type(exc).__name__}: {exc}", None))
    finally:
        connection.close()


def parametrize_in_process(vertices, faces):
    """Unwrap in a CPU worker and exchange arrays through an in-memory pipe."""
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_unwrap, args=(sender, vertices, faces))
    with receiver, sender:
        process.start()
        sender.close()
        try:
            response = receiver.recv()
        except EOFError:
            response = None
        except BaseException:
            process.terminate()
            raise
        finally:
            process.join()
        if response is None or process.exitcode != 0:
            raise RuntimeError(f"UV worker exited without a result (exit code {process.exitcode})")
        error, result = response
        if error is not None:
            raise RuntimeError(f"UV unwrapping failed: {error}")
        return result
