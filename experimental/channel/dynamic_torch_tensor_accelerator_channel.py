import logging
import time
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import ray
from ray.experimental.channel import utils
from ray.experimental.channel.torch_tensor_accelerator_channel import (
    TorchTensorAcceleratorChannel,
    _TorchTensorAcceleratorChannel,
    _torch_zeros_allocator,
    _TorchTensorMetadata,
)
from ray.experimental.channel.torch_tensor_type import TorchTensorType
from ray.util.annotations import DeveloperAPI

if TYPE_CHECKING:
    import torch
    from ray.experimental.channel.shared_memory_channel import Channel
    from ray.experimental.channel.intra_process_channel import IntraProcessChannel


logger = logging.getLogger(__name__)


@DeveloperAPI
class DynamicTorchTensorAcceleratorChannel(TorchTensorAcceleratorChannel):
    """
    A variant of TorchTensorAcceleratorChannel that supports dynamic locking via fbgate.
    
    This channel allows background threads to continue working during metadata reads
    by only acquiring the fbgate lock when receiving actual tensor data via NCCL.
    """

    def __init__(
        self,
        writer: ray.actor.ActorHandle,
        reader_and_node_list: List[Tuple["ray.actor.ActorHandle", str]],
        typ: "TorchTensorType",
        driver_actor_id: str,
        tensor_metadata_channel: Optional["Channel"] = None,
        _cpu_data_channel: Optional["Channel"] = None,
        _gpu_data_channel: Optional["_DynamicTorchTensorAcceleratorChannel"] = None,
        _local_channel: Optional["IntraProcessChannel"] = None,
    ):
        """
        Args:
            writer: The actor that may write to the channel.
            reader_and_node_list: A list of tuples, where each tuple contains a reader
                actor handle and the node ID where the actor is located.
            typ: Type information about the values passed through the channel.
            driver_actor_id: The actor ID of the DAGDriverProxyActor.
            tensor_metadata_channel: A shared-memory channel for sending tensor metadata.
            _cpu_data_channel: A shared-memory channel for sending non-tensor data.
            _gpu_data_channel: A channel for sending torch.Tensors via accelerator.
            _local_channel: A channel for sending data between the writer and local readers.
        
        Note:
            fbgate should be set using set_fbgate() method after initialization.
        """
        # Initialize fbgate as None, must be set using set_fbgate()
        self._fbgate = None
        
        # Need to handle _gpu_data_channel specially to use Dynamic version
        if _gpu_data_channel is None:
            (
                remote_reader_and_node_list,
                local_reader_and_node_list,
            ) = utils.split_readers_by_locality(writer, reader_and_node_list)
            
            if len(remote_reader_and_node_list) > 0:
                _gpu_data_channel = _DynamicTorchTensorAcceleratorChannel(
                    writer,
                    remote_reader_and_node_list,
                    typ,
                    _meta_channel=tensor_metadata_channel,
                )
        
        # Call parent constructor
        super().__init__(
            writer=writer,
            reader_and_node_list=reader_and_node_list,
            typ=typ,
            driver_actor_id=driver_actor_id,
            tensor_metadata_channel=tensor_metadata_channel,
            _cpu_data_channel=_cpu_data_channel,
            _gpu_data_channel=_gpu_data_channel,
            _local_channel=_local_channel,
        )

    def set_fbgate(self, fbgate: Any) -> None:
        """
        Set the fbgate object for synchronization.
        
        Args:
            fbgate: The fbgate object to use for locking during tensor reads.
        """
        self._fbgate = fbgate
        # Also update the internal GPU data channel's fbgate
        if hasattr(self._gpu_data_channel, 'set_fbgate'):
            self._gpu_data_channel.set_fbgate(fbgate)
        logger.info(f"[DynamicChannel] fbgate has been set")

    def get_fbgate(self) -> Optional[Any]:
        """
        Get the current fbgate object.
        
        Returns:
            The fbgate object, or None if not set.
        """
        return self._fbgate

    def read(self, timeout: Optional[float] = None) -> Any:
        """
        Read a value with fbgate support for fine-grained locking.
        
        The read process is split into phases:
        1. Read metadata (lightweight, no fbgate needed)
        2. Acquire fbgate lock
        3. Receive actual tensor data via NCCL
        4. Release fbgate lock
        5. Read and deserialize CPU data if needed
        """
        self.ensure_registered_as_reader()

        # If the reader is the same actor as the writer, use local channel
        reader = utils.get_self_actor()
        if reader == self._writer:
            assert self._local_channel is not None
            return self._local_channel.read()

        # First, read the tensor data (this will use fbgate internally in _DynamicTorchTensorAcceleratorChannel)
        time_start = time.time()
        logger.info(f"[DynamicChannel] Starting tensor read operation")
        
        tensors = self._gpu_data_channel.read(timeout)
        
        time_end = time.time()
        logger.info(f"[DynamicChannel] Tensor read completed in {time_end - time_start:.6f} seconds")

        if self._cpu_data_channel is None:
            # Handle _direct_return=True
            assert len(tensors) == 1
            data = tensors[0]
        else:
            # Read CPU data after tensor data is received
            data = self._recv_cpu_and_gpu_data(tensors, timeout)

        return data

    def __reduce__(self):
        return (
            self.__class__,
            (
                self._writer,
                self._reader_and_node_list,
                self._typ,
                None,  # driver_actor_id
                None,  # tensor_metadata_channel
                self._cpu_data_channel,
                self._gpu_data_channel,
                self._local_channel,
            ),
        )


class _DynamicTorchTensorAcceleratorChannel(_TorchTensorAcceleratorChannel):
    """
    Internal channel for transferring torch.Tensors with fbgate support.
    
    This class splits the read operation into two phases:
    1. Read metadata (without fbgate)
    2. Receive tensor data (with fbgate)
    """

    def __init__(
        self,
        writer: ray.actor.ActorHandle,
        reader_and_node_list: List[Tuple["ray.actor.ActorHandle", str]],
        typ: "TorchTensorType",
        _meta_channel: Optional["Channel"] = None,
    ):
        """
        Args:
            writer: The actor that may write to the channel.
            reader_and_node_list: A list of tuples containing reader actors and node IDs.
            typ: Type information about the values passed through the channel.
            _meta_channel: A shared-memory channel for sending tensor metadata.
        
        Note:
            fbgate should be set using set_fbgate() method after initialization.
        """
        super().__init__(
            writer=writer,
            reader_and_node_list=reader_and_node_list,
            typ=typ,
            _meta_channel=_meta_channel,
        )
        # Initialize fbgate as None, must be set using set_fbgate()
        self._fbgate = None

    def set_fbgate(self, fbgate: Any) -> None:
        """
        Set the fbgate object for synchronization.
        
        Args:
            fbgate: The fbgate object to use for locking during tensor reads.
        """
        self._fbgate = fbgate
        logger.info(f"[_DynamicChannel] fbgate has been set")

    def get_fbgate(self) -> Optional[Any]:
        """
        Get the current fbgate object.
        
        Returns:
            The fbgate object, or None if not set.
        """
        return self._fbgate

    def read(
        self,
        timeout: Optional[float] = None,
    ) -> List["torch.Tensor"]:
        """
        Receive a list of tensors with fbgate support.

        Phase 1: Read tensor metadata (without fbgate, allows background threads to work)
        Phase 2: Acquire fbgate and receive actual tensor data via NCCL
        Phase 3: Release fbgate

        Args:
            timeout: The maximum time in seconds to wait for reading.

        Returns:
            A list of received torch.Tensors.
        """
        self.ensure_registered_as_reader()

        # Phase 1: Read metadata without holding fbgate
        # This allows background threads to continue working
        time_meta_start = time.time()
        
        meta_list: List[_TorchTensorMetadata] = self._get_recv_tensors_metadata(timeout)
        
        time_meta_end = time.time()

        # Phase 2 & 3: Acquire fbgate, receive tensor data, then release
        bufs: List["torch.Tensor"] = []
        
        if self._fbgate is not None:
            time_lock_start = time.time()
            logger.info(f"[DynamicChannel] Phase 2: Acquiring fbgate before tensor receive")
            
            with self._fbgate.foreground():
                time_lock_acquired = time.time()
                logger.info(f"[DynamicChannel] Phase 2: fbgate acquired in "
                           f"{time_lock_acquired - time_lock_start:.6f} seconds, receiving tensors")
                
                # Receive actual tensor data via NCCL
                for meta in meta_list:
                    buf = self._accelerator_group.recv(
                        meta.shape, meta.dtype, self._writer_rank, _torch_zeros_allocator
                    )
                    bufs.append(buf)
                
                time_recv_end = time.time()
        else:
            # No fbgate available, receive without lock
            logger.info(f"[DynamicChannel] No fbgate available, receiving tensors without lock")
            time_recv_start = time.time()
            
            for meta in meta_list:
                buf = self._accelerator_group.recv(
                    meta.shape, meta.dtype, self._writer_rank, _torch_zeros_allocator
                )
                bufs.append(buf)
            
            time_recv_end = time.time()
            logger.info(f"[DynamicChannel] Tensors received in "
                       f"{time_recv_end - time_recv_start:.6f} seconds (no fbgate)")

        return bufs
